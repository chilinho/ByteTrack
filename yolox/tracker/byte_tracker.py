import numpy as np
from collections import deque
import os
import os.path as osp
import copy
import time
import torch
import torch.nn.functional as F

from .kalman_filter import KalmanFilter
from yolox.tracker import matching
from .basetrack import BaseTrack, TrackState

class STrack(BaseTrack):
    # A track is a latent trajectory hypothesis, not just the last detection box.
    # It stores geometry, confidence, lifecycle state, and the Kalman posterior.
    shared_kalman = KalmanFilter()
    def __init__(self, tlwh, score):

        # wait activate
        self._tlwh = np.asarray(tlwh, dtype=np.float32)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False

        self.score = score
        self.tracklet_len = 0

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    @staticmethod
    def multi_predict(stracks):
        if len(stracks) > 0:
            # ByteTrack predicts every active/lost hypothesis before matching so the
            # assignment is solved around expected motion, not raw previous boxes.
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][7] = 0
            multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(multi_mean, multi_covariance)
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                stracks[i].mean = mean
                stracks[i].covariance = cov

    def activate(self, kalman_filter, frame_id):
        """Start a new tracklet"""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xyah(self._tlwh))

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        # self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score

    def update(self, new_track, frame_id):
        """
        Update a matched track
        :type new_track: STrack
        :type frame_id: int
        :type update_feature: bool
        :return:
        """
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_tlwh))
        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score

    @property
    # @jit(nopython=True)
    def tlwh(self):
        """Get current position in bounding box format `(top left x, top left y,
                width, height)`.
        """
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    # @jit(nopython=True)
    def tlbr(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    # @jit(nopython=True)
    def tlwh_to_xyah(tlwh):
        """Convert bounding box to format `(center x, center y, aspect ratio,
        height)`, where the aspect ratio is `width / height`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    def to_xyah(self):
        return self.tlwh_to_xyah(self.tlwh)

    @staticmethod
    # @jit(nopython=True)
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    # @jit(nopython=True)
    def tlwh_to_tlbr(tlwh):
        ret = np.asarray(tlwh).copy()
        ret[2:] += ret[:2]
        return ret

    def __repr__(self):
        return 'OT_{}_({}-{})'.format(self.track_id, self.start_frame, self.end_frame)


class BYTETracker(object):
    def __init__(self, args, frame_rate=30):
        self.tracked_stracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]

        self.frame_id = 0
        self.args = args
        #self.det_thresh = args.track_thresh
        self.det_thresh = args.track_thresh + 0.1
        self.buffer_size = int(frame_rate / 30.0 * args.track_buffer)
        self.max_time_lost = self.buffer_size
        self.kalman_filter = KalmanFilter()
        # Aggregate profiling over the whole run. These statistics measure the
        # tracker only, i.e. the time spent inside BYTETracker.update(...).
        self.timing_stats = self._empty_timing_stats()
        self.count_stats = self._empty_count_stats()
        # Snapshot of the most recent frame, useful for debugging.
        self.last_timing_stats = {}
        self.last_count_stats = {}
        # Full per-frame history used to export CSV traces after a demo/eval run.
        self.frame_stats_history = []

    @staticmethod
    def _empty_timing_stats():
        return {
            "frames": 0,
            "total_update_time": 0.0,
            "preprocess_time": 0.0,
            "first_association_time": 0.0,
            "second_association_time": 0.0,
            "unconfirmed_time": 0.0,
            "new_track_time": 0.0,
            "state_update_time": 0.0,
        }

    @staticmethod
    def _empty_count_stats():
        return {
            "frames": 0,
            "high_score_detections": 0,
            "low_score_detections": 0,
            "first_matches": 0,
            "second_matches": 0,
            "unconfirmed_matches": 0,
            "new_tracks": 0,
            "lost_tracks": 0,
            "removed_tracks": 0,
            "output_tracks": 0,
        }

    def _accumulate_stats(self, stats, frame_stats):
        # Accumulate per-frame values into a run-level summary.
        stats["frames"] += 1
        for key, value in frame_stats.items():
            stats[key] += value

    @staticmethod
    def _with_averages(stats):
        # Return both totals and per-frame averages in one object to simplify
        # logging and JSON export.
        summary = dict(stats)
        frames = max(stats["frames"], 1)
        for key, value in stats.items():
            if key == "frames":
                continue
            summary["avg_" + key] = value / frames
        return summary

    def get_timing_stats(self):
        return self._with_averages(self.timing_stats)

    def get_count_stats(self):
        return self._with_averages(self.count_stats)

    def get_frame_stats_history(self):
        # Return a shallow copy so callers can export statistics without
        # mutating the tracker internals.
        return list(self.frame_stats_history)

    def update(self, output_results, img_info, img_size):
        # Start a tracker-only timer. Detector inference is measured elsewhere.
        frame_start = time.perf_counter()
        self.frame_id += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []
        frame_timing = {
            "preprocess_time": 0.0,
            "first_association_time": 0.0,
            "second_association_time": 0.0,
            "unconfirmed_time": 0.0,
            "new_track_time": 0.0,
            "state_update_time": 0.0,
        }

        # Preprocess tracker inputs: decode detection tensors and rescale boxes
        # from network resolution back to the original image geometry.
        preprocess_start = time.perf_counter()
        if output_results.shape[1] == 5:
            scores = output_results[:, 4]
            bboxes = output_results[:, :4]
        else:
            output_results = output_results.cpu().numpy()
            scores = output_results[:, 4] * output_results[:, 5]
            bboxes = output_results[:, :4]  # x1y1x2y2
        img_h, img_w = img_info[0], img_info[1]
        scale = min(img_size[0] / float(img_h), img_size[1] / float(img_w))
        bboxes /= scale

        remain_inds = scores > self.args.track_thresh
        inds_low = scores > 0.1
        inds_high = scores < self.args.track_thresh

        inds_second = np.logical_and(inds_low, inds_high)
        dets_second = bboxes[inds_second]
        dets = bboxes[remain_inds]
        scores_keep = scores[remain_inds]
        scores_second = scores[inds_second]

        if len(dets) > 0:
            '''Detections'''
            detections = [STrack(STrack.tlbr_to_tlwh(tlbr), s) for
                          (tlbr, s) in zip(dets, scores_keep)]
        else:
            detections = []

        # Split current hypotheses between confirmed trajectories and one-frame
        # tracklets. Unconfirmed tracklets are treated separately because they are
        # the most likely false positives.
        unconfirmed = []
        tracked_stracks = []  # type: list[STrack]
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)
        frame_timing["preprocess_time"] = time.perf_counter() - preprocess_start

        # Step 2: conservative association with high-confidence detections. This
        # pass updates the most reliable trajectories first.
        first_assoc_start = time.perf_counter()
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        # Kalman prediction propagates each trajectory hypothesis one frame ahead.
        STrack.multi_predict(strack_pool)
        dists = matching.iou_distance(strack_pool, detections)
        if not self.args.mot20:
            dists = matching.fuse_score(dists, detections)
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.args.match_thresh)
        first_match_count = len(matches)

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            if track.state == TrackState.Tracked:
                track.update(detections[idet], self.frame_id)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)
        frame_timing["first_association_time"] = time.perf_counter() - first_assoc_start

        # Step 3: ByteTrack's key idea. Unmatched tracked states are allowed to
        # recover using intermediate-score detections if the geometry is coherent.
        second_assoc_start = time.perf_counter()
        if len(dets_second) > 0:
            detections_second = [STrack(STrack.tlbr_to_tlwh(tlbr), s) for
                          (tlbr, s) in zip(dets_second, scores_second)]
        else:
            detections_second = []
        r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
        dists = matching.iou_distance(r_tracked_stracks, detections_second)
        matches, u_track, u_detection_second = matching.linear_assignment(dists, thresh=0.5)
        second_match_count = len(matches)
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        for it in u_track:
            track = r_tracked_stracks[it]
            if not track.state == TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)
        frame_timing["second_association_time"] = time.perf_counter() - second_assoc_start

        # Step 4: one-frame hypotheses are filtered with a dedicated association
        # pass to avoid promoting transient false alarms into stable identities.
        unconfirmed_start = time.perf_counter()
        detections = [detections[i] for i in u_detection]
        dists = matching.iou_distance(unconfirmed, detections)
        if not self.args.mot20:
            dists = matching.fuse_score(dists, detections)
        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)
        unconfirmed_match_count = len(matches)
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_starcks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)
        frame_timing["unconfirmed_time"] = time.perf_counter() - unconfirmed_start

        # Step 5: birth new tracks only from sufficiently confident detections.
        # The birth threshold is intentionally stricter than the recovery path.
        new_track_start = time.perf_counter()
        new_track_count = 0
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.det_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id)
            activated_starcks.append(track)
            new_track_count += 1
        frame_timing["new_track_time"] = time.perf_counter() - new_track_start

        # Step 6: update the global tracker state and age out stale lost tracks.
        state_update_start = time.perf_counter()
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        # print('Ramained match {} s'.format(t4-t3))

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)
        # Only activated tracks are emitted as valid online trajectories.
        output_stracks = [track for track in self.tracked_stracks if track.is_activated]
        frame_timing["state_update_time"] = time.perf_counter() - state_update_start
        frame_timing["total_update_time"] = time.perf_counter() - frame_start

        frame_counts = {
            "high_score_detections": len(dets),
            "low_score_detections": len(dets_second),
            "first_matches": first_match_count,
            "second_matches": second_match_count,
            "unconfirmed_matches": unconfirmed_match_count,
            "new_tracks": new_track_count,
            "lost_tracks": len(lost_stracks),
            "removed_tracks": len(removed_stracks),
            "output_tracks": len(output_stracks),
        }
        self.last_timing_stats = dict(frame_timing)
        self.last_count_stats = dict(frame_counts)
        self._accumulate_stats(self.timing_stats, frame_timing)
        self._accumulate_stats(self.count_stats, frame_counts)
        # Keep a per-frame trace so later analysis can identify where the second
        # association is useful and which frames are computationally expensive.
        self.frame_stats_history.append({
            "frame_id": self.frame_id,
            "total_update_time_ms": frame_timing["total_update_time"] * 1000.0,
            "preprocess_time_ms": frame_timing["preprocess_time"] * 1000.0,
            "first_association_time_ms": frame_timing["first_association_time"] * 1000.0,
            "second_association_time_ms": frame_timing["second_association_time"] * 1000.0,
            "unconfirmed_time_ms": frame_timing["unconfirmed_time"] * 1000.0,
            "new_track_time_ms": frame_timing["new_track_time"] * 1000.0,
            "state_update_time_ms": frame_timing["state_update_time"] * 1000.0,
            **frame_counts,
        })

        return output_stracks


def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.track_id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[t.track_id] = t
    for t in tlistb:
        tid = t.track_id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb):
    pdist = matching.iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if not i in dupa]
    resb = [t for i, t in enumerate(stracksb) if not i in dupb]
    return resa, resb
