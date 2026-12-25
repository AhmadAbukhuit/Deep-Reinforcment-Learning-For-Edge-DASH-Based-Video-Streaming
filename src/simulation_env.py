import csv
import math
from collections import deque
from pathlib import Path

import numpy as np
import yaml

DEFAULT_NET_CFG = {
    "mbs_radius_m": 500.0,
    "num_sbs": 5,
    "sbs_radius_m": 200.0,
    "mbs_bw_mhz": 10.0,
    "sbs_bw_mhz": 5.0,
    "mbs_tx_dbm": 43.0,
    "sbs_tx_dbm": 30.0,
    "noise_psd_dbm_hz": -174.0,
    "noise_figure_db": 7.0,
    "ext_interference_dbm": -88.0,
    "shadowing_std_db": 6.0,
    "fading_corr": 0.85,
    "max_spectral_eff": 6.0,
    "mobility_std_m": 1.5,
    "min_rate_bps": 50_000.0,
    "trace_len": 2000,
    # Caching / transcoding / backhaul
    "num_videos": 10,
    "zipf_zeta": 1.2,
    "sbs_cache_top_k": 5,
    "mec_cache_mid_k": 6,
    "mec_cache_hd_k": 3,
    "mec_cpu_ghz": 25.0,
    "transcode_cycles_per_byte": 5900.0,
    "cloud_rtt_sec": 0.08,
    "cloud_backhaul_mbps": 20.0,
}


def load_default_net_cfg(config_path="config/default_params.yaml"):
    """Loads merged network + caching settings from YAML with safe defaults."""
    cfg = dict(DEFAULT_NET_CFG)
    path = Path(config_path)
    if path.exists():
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        for section in ("network", "caching"):
            if isinstance(raw.get(section), dict):
                cfg.update(raw[section])
    return cfg


def zipf_probabilities(num_videos, zeta):
    ranks = np.arange(1, num_videos + 1, dtype=np.float64)
    weights = np.power(ranks, -zeta)
    return weights / np.sum(weights)


def generate_hetnet_scenario(num_users, trace_len=None, seed=42, net_cfg=None):
    """
    Generates a physically grounded 2-tier HetNet (1 MBS + num_sbs SBSs) scenario
    with isolated randomness, pedestrian mobility, correlated log-normal shadowing,
    correlated Rayleigh fading, 3GPP path loss, equal-share per-BS OFDMA allocation,
    and Zipf video popularity assignment.

    Returns a dict with:
      - rates_bps:        float64 (trace_len, num_users)
      - attached_to_sbs:  bool    (trace_len, num_users)
      - serving_bs:       int32   (trace_len, num_users)  (0 = MBS, 1..num_sbs = SBS)
      - user_videos:      int32   (num_users,)
      - topology:         dict    {'MBS': {...}, 'SBS': [...]}
      - net_cfg:          dict
    """
    cfg = load_default_net_cfg()
    if net_cfg:
        cfg.update(net_cfg)
    if trace_len is None:
        trace_len = int(cfg["trace_len"])

    rng = np.random.Generator(np.random.PCG64(seed))

    mbs_radius = float(cfg["mbs_radius_m"])
    num_sbs = int(cfg["num_sbs"])
    sbs_radius = float(cfg["sbs_radius_m"])
    mbs_bw_hz = float(cfg["mbs_bw_mhz"]) * 1e6
    sbs_bw_hz = float(cfg["sbs_bw_mhz"]) * 1e6
    mbs_tx_dbm = float(cfg["mbs_tx_dbm"])
    sbs_tx_dbm = float(cfg["sbs_tx_dbm"])
    noise_psd = float(cfg["noise_psd_dbm_hz"])
    noise_fig = float(cfg["noise_figure_db"])
    ext_interf_mw = 10.0 ** (float(cfg["ext_interference_dbm"]) / 10.0)
    shadow_std = float(cfg["shadowing_std_db"])
    rho = float(cfg["fading_corr"])
    innov_scale = math.sqrt(max(0.0, 1.0 - rho * rho))
    max_se = float(cfg["max_spectral_eff"])
    mob_std = float(cfg["mobility_std_m"])
    min_rate_bps = float(cfg["min_rate_bps"])
    num_videos = int(cfg["num_videos"])
    zipf_zeta = float(cfg["zipf_zeta"])

    # Topology: 1 MBS at origin, num_sbs SBSs in [120, 380] m annulus
    sbs_coords = np.zeros((num_sbs, 2), dtype=np.float64)
    sbs_list = []
    for k in range(num_sbs):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(120.0, max(130.0, mbs_radius - 120.0))
        x = r * math.cos(angle)
        y = r * math.sin(angle)
        sbs_coords[k, 0] = x
        sbs_coords[k, 1] = y
        sbs_list.append({"id": f"SBS_{k+1}", "x": float(x), "y": float(y), "radius": sbs_radius})

    topology = {
        "MBS": {"id": "MBS_1", "x": 0.0, "y": 0.0, "radius": mbs_radius},
        "SBS": sbs_list,
    }

    # Initial user positions (homogeneous PPP conditioned on num_users in disk)
    u_angles = rng.uniform(0.0, 2.0 * math.pi, size=num_users)
    u_radii = np.sqrt(rng.uniform(0.0, 1.0, size=num_users)) * mbs_radius
    user_pos = np.column_stack([u_radii * np.cos(u_angles), u_radii * np.sin(u_angles)])

    # Zipf video assignments per user
    v_probs = zipf_probabilities(num_videos, zipf_zeta)
    user_videos = rng.choice(num_videos, size=num_users, p=v_probs).astype(np.int32)

    num_bs = 1 + num_sbs  # BS 0 = MBS, BS 1..num_sbs = SBS
    # Correlated AR(1) shadowing (dB) and complex Rayleigh fading per (user, bs)
    shadow_db = rng.normal(0.0, shadow_std, size=(num_users, num_bs))
    fading_re = rng.normal(0.0, math.sqrt(0.5), size=(num_users, num_bs))
    fading_im = rng.normal(0.0, math.sqrt(0.5), size=(num_users, num_bs))

    rates_bps = np.zeros((trace_len, num_users), dtype=np.float64)
    attached_to_sbs = np.zeros((trace_len, num_users), dtype=bool)
    serving_bs = np.zeros((trace_len, num_users), dtype=np.int32)

    noise_mw_per_hz = 10.0 ** ((noise_psd + noise_fig) / 10.0)
    bs_coords = np.vstack([np.zeros((1, 2), dtype=np.float64), sbs_coords])

    for t in range(trace_len):
        if t > 0:
            # Pedestrian random-walk mobility reflected inside MBS disk
            step = rng.normal(0.0, mob_std, size=(num_users, 2))
            user_pos += step
            dists_origin = np.hypot(user_pos[:, 0], user_pos[:, 1])
            outside = dists_origin > mbs_radius
            if np.any(outside):
                scale = (2.0 * mbs_radius - dists_origin[outside]) / np.maximum(dists_origin[outside], 1e-6)
                scale = np.clip(scale, 0.0, 1.0)
                user_pos[outside] *= scale[:, None]

            # Update correlated shadowing & Rayleigh fading
            shadow_db = rho * shadow_db + innov_scale * rng.normal(0.0, shadow_std, size=(num_users, num_bs))
            fading_re = rho * fading_re + innov_scale * rng.normal(0.0, math.sqrt(0.5), size=(num_users, num_bs))
            fading_im = rho * fading_im + innov_scale * rng.normal(0.0, math.sqrt(0.5), size=(num_users, num_bs))

        # Distances from each user to all BSs: shape (num_users, num_bs)
        diff = user_pos[:, None, :] - bs_coords[None, :, :]
        dists = np.hypot(diff[:, :, 0], diff[:, :, 1])
        dists_km = np.maximum(dists, 10.0) / 1000.0

        # Associate users with nearest SBS inside sbs_radius_m (small-cell offloading), else MBS
        sbs_dists = dists[:, 1:]  # (num_users, num_sbs)
        nearest_sbs_idx = np.argmin(sbs_dists, axis=1)
        nearest_sbs_dist = sbs_dists[np.arange(num_users), nearest_sbs_idx]
        in_sbs = nearest_sbs_dist <= sbs_radius

        chosen_bs = np.where(in_sbs, 1 + nearest_sbs_idx, 0)
        serving_bs[t] = chosen_bs
        attached_to_sbs[t] = in_sbs

        # Equal-share OFDMA bandwidth per serving BS
        bs_counts = np.bincount(chosen_bs, minlength=num_bs)
        bs_bw = np.where(chosen_bs == 0, mbs_bw_hz, sbs_bw_hz)
        user_bw = bs_bw / np.maximum(bs_counts[chosen_bs], 1)

        # 3GPP Urban Macro / Micro path loss
        d_serv_km = dists_km[np.arange(num_users), chosen_bs]
        pl_mbs = 128.1 + 37.6 * np.log10(d_serv_km)
        pl_sbs = 140.7 + 36.7 * np.log10(d_serv_km)
        pl_db = np.where(chosen_bs == 0, pl_mbs, pl_sbs)

        tx_dbm = np.where(chosen_bs == 0, mbs_tx_dbm, sbs_tx_dbm)
        sh_db = shadow_db[np.arange(num_users), chosen_bs]
        fad_pwr = fading_re[np.arange(num_users), chosen_bs] ** 2 + fading_im[np.arange(num_users), chosen_bs] ** 2
        fad_pwr = np.maximum(fad_pwr, 1e-4)

        rx_mw = (10.0 ** ((tx_dbm - pl_db + sh_db) / 10.0)) * fad_pwr

        # Thermal noise over allocated sub-band + proportionally scaled external interference
        noise_mw = noise_mw_per_hz * user_bw
        interf_mw = ext_interf_mw * (user_bw / bs_bw)
        sinr = rx_mw / (noise_mw + interf_mw)

        spec_eff = np.minimum(max_se, np.log2(1.0 + sinr))
        rates_bps[t] = np.maximum(min_rate_bps, user_bw * spec_eff)

    return {
        "rates_bps": rates_bps,
        "attached_to_sbs": attached_to_sbs,
        "serving_bs": serving_bs,
        "user_videos": user_videos,
        "topology": topology,
        "net_cfg": cfg,
    }


def save_trace_csv(rates_bps, path):
    """Saves a (trace_len, num_users) rate array in Mbps to CSV (one column per user)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rates_mbps = np.asarray(rates_bps, dtype=np.float64) / 1_000_000.0
    np.savetxt(p, rates_mbps, delimiter=",", fmt="%.6f")


class NetworkEnvironment:
    """
    Provides per-user downlink capacities (bps) and BS attachment flags from either
    an in-memory HetNet scenario dict or a multi-column CSV trace file.
    """
    def __init__(self, trace_source, net_cfg=None):
        self.net_cfg = load_default_net_cfg()
        if net_cfg:
            self.net_cfg.update(net_cfg)

        self.trace_file = None
        self.trace_matrix = None          # float64 (trace_len, num_users) in bps
        self.attached_to_sbs = None       # bool    (trace_len, num_users)
        self.user_videos = None           # int32   (num_users,)
        self.topology = None
        self.trace_index = 0
        self.trace_len = 0
        self.num_users = 0

        if isinstance(trace_source, dict):
            self._load_scenario(trace_source)
        else:
            self.trace_file = str(trace_source)
            self._load_trace(self.trace_file)

    def _load_scenario(self, scenario):
        rates = np.asarray(scenario["rates_bps"], dtype=np.float64)
        if rates.ndim == 1:
            rates = rates[:, None]
        self.trace_matrix = rates
        self.trace_len, self.num_users = rates.shape

        if "attached_to_sbs" in scenario and scenario["attached_to_sbs"] is not None:
            att = np.asarray(scenario["attached_to_sbs"], dtype=bool)
            self.attached_to_sbs = att if att.ndim == 2 else att[:, None]
        else:
            self.attached_to_sbs = np.ones((self.trace_len, self.num_users), dtype=bool)

        if "user_videos" in scenario and scenario["user_videos"] is not None:
            self.user_videos = np.asarray(scenario["user_videos"], dtype=np.int32)
        if "topology" in scenario:
            self.topology = scenario["topology"]
        if "net_cfg" in scenario and isinstance(scenario["net_cfg"], dict):
            self.net_cfg.update(scenario["net_cfg"])

    def _load_trace(self, trace_file):
        try:
            rows = []
            with open(trace_file, "r") as f:
                reader = csv.reader(f)
                for row in reader:
                    vals = [float(x) for x in row if x.strip() != ""]
                    if vals:
                        rows.append(vals)
            if not rows:
                raise ValueError("Empty trace file")
            # Ensure rectangular matrix (pad/truncate rarely needed for valid CSVs)
            min_cols = min(len(r) for r in rows)
            mat_mbps = np.asarray([r[:min_cols] for r in rows], dtype=np.float64)
            self.trace_matrix = mat_mbps * 1_000_000.0
            self.trace_len, self.num_users = self.trace_matrix.shape
            self.attached_to_sbs = np.ones((self.trace_len, self.num_users), dtype=bool)
            print(f"Loaded trace file: {trace_file} with shape ({self.trace_len}, {self.num_users}).")
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error loading trace file '{trace_file}': {exc}. Using synthetic fallback.")
            fallback = generate_hetnet_scenario(num_users=1, trace_len=1000, seed=0, net_cfg=self.net_cfg)
            self._load_scenario(fallback)

    def _adapt_to_num_users(self, num_users):
        if self.num_users == num_users:
            return
        if self.num_users == 1:
            # Broadcast single-column trace if a legacy 1-column CSV is ever provided
            self.trace_matrix = np.repeat(self.trace_matrix, num_users, axis=1)
            self.attached_to_sbs = np.repeat(self.attached_to_sbs, num_users, axis=1)
            self.num_users = num_users
        else:
            raise ValueError(
                f"Trace has {self.num_users} user columns, expected {num_users}."
            )

    def peek_step(self, num_users=None):
        """Returns (rates_bps, attached_to_sbs) at current trace_index without advancing."""
        idx = self.trace_index % self.trace_len
        rates = self.trace_matrix[idx]
        att = self.attached_to_sbs[idx]
        if num_users is not None and rates.shape[0] != num_users:
            self._adapt_to_num_users(num_users)
            rates = self.trace_matrix[idx]
            att = self.attached_to_sbs[idx]
        return rates.copy(), att.copy()

    def get_throughput(self, num_users=None):
        """Returns per-user downlink capacities (bps) for the current step and advances index."""
        rates, _ = self.peek_step(num_users=num_users)
        self.trace_index = (self.trace_index + 1) % self.trace_len
        return rates

    def get_step_state(self, num_users=None):
        """Returns (rates_bps, attached_to_sbs) for the current step and advances index."""
        rates, att = self.peek_step(num_users=num_users)
        self.trace_index = (self.trace_index + 1) % self.trace_len
        return rates, att


class SingleUserPlayer:
    """
    Simulates a single DASH client buffer, history, cache-tier observability,
    and Eq. (1) played-bitrate QoE metrics.
    """
    VIDEO_BITRATES = {
        0: 300_000,   # 300 kbps (240p)
        1: 750_000,   # 750 kbps (360p)
        2: 1_200_000, # 1.2 Mbps (480p)
        3: 1_850_000, # 1.85 Mbps (720p)
        4: 2_850_000, # 2.85 Mbps (1080p)
        5: 4_300_000, # 4.3 Mbps (1440p)
    }
    NUM_BITRATES = len(VIDEO_BITRATES)
    CHUNK_DURATION_SEC = 1.0
    MAX_BUFFER_SEC = 15.0
    MIN_BUFFER_SEC = 2.0
    HISTORY_LEN = 8

    def __init__(self, user_id, video_id=0):
        self.user_id = user_id
        self.video_id = int(video_id)
        self.buffer_sec = self.MIN_BUFFER_SEC
        self.total_rebuffering_sec = 0.0
        self.last_bitrate_choice = 0
        self.current_download_rate_bps = 0.0
        self.step_count = 0

        self.throughput_history = deque(np.zeros(self.HISTORY_LEN, dtype=np.float64), maxlen=self.HISTORY_LEN)
        self.buffer_history = deque(np.zeros(self.HISTORY_LEN, dtype=np.float64), maxlen=self.HISTORY_LEN)
        self.bitrate_choice_history = deque(np.zeros(self.HISTORY_LEN, dtype=np.float64), maxlen=self.HISTORY_LEN)
        # Updated each step by MultiUserVideoEnvironment:
        # 1.0 = direct Edge/MEC cache hit, 0.5 = MEC transcode, 0.0 = Cloud backhaul
        self.cache_tier_features = np.zeros(self.NUM_BITRATES, dtype=np.float32)

    def reset(self, video_id=None):
        vid = self.video_id if video_id is None else int(video_id)
        self.__init__(self.user_id, video_id=vid)

    def get_state(self):
        """
        Returns normalized 32-dim per-user state vector:
          [buffer(1), last_bitrate(1), throughput_hist(8), buffer_hist(8),
           bitrate_choice_hist(8), cache_tier_features(6)]
        """
        max_br = float(max(self.VIDEO_BITRATES.values()))
        norm_buffer = self.buffer_sec / self.MAX_BUFFER_SEC
        norm_last_bitrate = self.last_bitrate_choice / (self.NUM_BITRATES - 1)

        norm_throughput_history = np.clip(np.asarray(self.throughput_history, dtype=np.float32) / max_br, 0.0, 4.0)
        norm_buffer_history = np.asarray(self.buffer_history, dtype=np.float32) / self.MAX_BUFFER_SEC
        norm_bitrate_choice_history = np.asarray(self.bitrate_choice_history, dtype=np.float32) / (self.NUM_BITRATES - 1)

        state = np.concatenate([
            np.array([norm_buffer, norm_last_bitrate], dtype=np.float32),
            norm_throughput_history,
            norm_buffer_history,
            norm_bitrate_choice_history,
            self.cache_tier_features.astype(np.float32),
        ])
        return state

    def get_qoe_components(self, chosen_bitrate_level, rebuffering_in_step):
        """
        Calculates Eq. (1) QoE using PLAYED chunk bitrate:
          QoE_{u,t} = q(R_{u,t}) - alpha * T_{stall,u,t} - beta * |R_{u,t} - R_{u,t-1}|
        """
        chosen_bitrate_mbps = self.VIDEO_BITRATES[int(chosen_bitrate_level)] / 1_000_000.0
        last_bitrate_mbps = self.VIDEO_BITRATES[int(self.last_bitrate_choice)] / 1_000_000.0

        alpha = 4.3
        beta = 1.0

        quality_utility = chosen_bitrate_mbps
        rebuf_penalty = alpha * float(rebuffering_in_step)
        if self.step_count == 0:
            switch_penalty = 0.0
        else:
            switch_penalty = beta * abs(chosen_bitrate_mbps - last_bitrate_mbps)

        net_qoe = quality_utility - rebuf_penalty - switch_penalty
        return {
            "quality_utility": quality_utility,
            "rebuf_penalty": rebuf_penalty,
            "switch_penalty": switch_penalty,
            "net_qoe": net_qoe,
            "training_reward": net_qoe,
        }

    def update_buffer_and_rebuff(self, download_duration_sec):
        """
        Updates playback buffer (clamped to MAX_BUFFER_SEC) and returns rebuffering seconds.
        """
        dl = min(float(download_duration_sec), self.MAX_BUFFER_SEC)
        if self.buffer_sec < dl:
            rebuffering_in_step = dl - self.buffer_sec
            self.total_rebuffering_sec += rebuffering_in_step
            self.buffer_sec = self.CHUNK_DURATION_SEC
        else:
            rebuffering_in_step = 0.0
            self.buffer_sec = min(self.MAX_BUFFER_SEC, (self.buffer_sec - dl) + self.CHUNK_DURATION_SEC)
        return rebuffering_in_step

    def update_history(self, effective_rate_bps, new_buffer_sec, chosen_bitrate_level):
        self.throughput_history.append(float(effective_rate_bps))
        self.buffer_history.append(float(new_buffer_sec))
        self.bitrate_choice_history.append(int(chosen_bitrate_level))


class MultiUserVideoEnvironment:
    """
    Multi-user Edge-DASH environment with:
      - Per-user OFDMA Shannon link rates (from NetworkEnvironment)
      - Zipf popularity-aware Tier 2 SBS & Tier 3 MEC caching
      - Shared 25 GHz MEC real-time transcoding delays
      - Shared finite wired Cloud backhaul delays + RTT
      - Played-bitrate Eq. (1) QoE evaluation
    """
    def __init__(self, network_env, num_users, net_cfg=None, seed=42):
        self.network_env = network_env
        self.num_users = int(num_users)
        self.network_env._adapt_to_num_users(self.num_users)

        cfg = dict(self.network_env.net_cfg)
        if net_cfg:
            cfg.update(net_cfg)
        self.net_cfg = cfg

        self.num_videos = int(cfg["num_videos"])
        self.zipf_zeta = float(cfg["zipf_zeta"])
        self.sbs_cache_top_k = int(cfg["sbs_cache_top_k"])
        self.mec_cache_mid_k = int(cfg["mec_cache_mid_k"])
        self.mec_cache_hd_k = int(cfg["mec_cache_hd_k"])
        self.mec_cpu_hz = float(cfg["mec_cpu_ghz"]) * 1e9
        self.transcode_cpb = float(cfg["transcode_cycles_per_byte"])
        self.cloud_rtt_sec = float(cfg["cloud_rtt_sec"])
        self.cloud_backhaul_bps = float(cfg["cloud_backhaul_mbps"]) * 1e6

        if self.network_env.user_videos is not None and len(self.network_env.user_videos) >= self.num_users:
            user_videos = self.network_env.user_videos[:self.num_users]
        else:
            rng = np.random.Generator(np.random.PCG64(seed))
            probs = zipf_probabilities(self.num_videos, self.zipf_zeta)
            user_videos = rng.choice(self.num_videos, size=self.num_users, p=probs).astype(np.int32)

        self.users = [SingleUserPlayer(i, video_id=int(user_videos[i])) for i in range(self.num_users)]
        self.state_dim_per_user = 32
        self.state_dim = self.num_users * self.state_dim_per_user
        self.action_dim_per_user = SingleUserPlayer.NUM_BITRATES
        self._refresh_cache_tier_features()

    def _max_mec_cached_level(self, video_id):
        if video_id < self.mec_cache_hd_k:
            return 4
        if video_id < self.mec_cache_mid_k:
            return 3
        return -1

    def _classify_tier(self, video_id, level, is_sbs_attached):
        """
        Resolves the delivery tier for (video_id, bitrate_level, sbs_attachment):
          - 'Edge':          Tier 2 SBS direct cache hit (0 extra delay)
          - 'MEC_Cache':     Tier 3 MEC direct cache hit (0 extra delay)
          - 'MEC_Transcode': Tier 3 MEC transcoding from a cached higher level
          - 'Cloud':         Tier 4 origin fetch over shared wired backhaul
        """
        level = int(level)
        video_id = int(video_id)
        if is_sbs_attached and video_id < self.sbs_cache_top_k and level <= 1:
            return "Edge"
        if (video_id < self.mec_cache_mid_k and level in (2, 3)) or (
            video_id < self.mec_cache_hd_k and level == 4
        ):
            return "MEC_Cache"
        if level < self._max_mec_cached_level(video_id):
            return "MEC_Transcode"
        return "Cloud"

    def _refresh_cache_tier_features(self):
        _, att = self.network_env.peek_step(num_users=self.num_users)
        tier_val = {"Edge": 1.0, "MEC_Cache": 1.0, "MEC_Transcode": 0.5, "Cloud": 0.0}
        for i, user in enumerate(self.users):
            is_sbs = bool(att[i])
            feats = np.empty(SingleUserPlayer.NUM_BITRATES, dtype=np.float32)
            for lvl in range(SingleUserPlayer.NUM_BITRATES):
                feats[lvl] = tier_val[self._classify_tier(user.video_id, lvl, is_sbs)]
            user.cache_tier_features = feats

    def reset(self, start_index=None):
        if start_index is not None:
            self.network_env.trace_index = int(start_index) % self.network_env.trace_len
        for user in self.users:
            user.reset()
        self._refresh_cache_tier_features()
        return self.get_global_state()

    def get_global_state(self):
        return np.concatenate([user.get_state() for user in self.users]).astype(np.float32)

    def _compute_tier_delays(self, tiers, chunk_bits_list):
        num_trans = sum(1 for t in tiers if t == "MEC_Transcode")
        num_cloud = sum(1 for t in tiers if t == "Cloud")

        mec_cpu_share = self.mec_cpu_hz / max(num_trans, 1)
        bh_bw_share = self.cloud_backhaul_bps / max(num_cloud, 1)

        delays = np.zeros(len(tiers), dtype=np.float64)
        for i, (tier, c_bits) in enumerate(zip(tiers, chunk_bits_list)):
            if tier == "MEC_Transcode":
                chunk_bytes = c_bits / 8.0
                delays[i] = (chunk_bytes * self.transcode_cpb) / mec_cpu_share
            elif tier == "Cloud":
                delays[i] = self.cloud_rtt_sec + (c_bits / bh_bw_share)
        return delays

    def compute_myopic_oracle_actions(self):
        """
        One-step oracle baseline (upper-bound sanity check): peeks at the current
        step's exact per-user radio capacity and BS attachment (without advancing
        trace_index) and selects the bitrate maximizing immediate Eq. (1) QoE,
        including tier delay estimated from the single-user choice.
        """
        rates_bps, att = self.network_env.peek_step(num_users=self.num_users)
        # Approximate aggregate contention using current step's median choices first,
        # then do one fixed-point refinement pass for MEC/Cloud contention.
        actions = [0] * self.num_users
        for pass_idx in range(2):
            tiers_curr = [
                self._classify_tier(self.users[i].video_id, actions[i], bool(att[i]))
                for i in range(self.num_users)
            ]
            base_trans = sum(1 for t in tiers_curr if t == "MEC_Transcode")
            base_cloud = sum(1 for t in tiers_curr if t == "Cloud")
            new_actions = []
            for i, user in enumerate(self.users):
                is_sbs = bool(att[i])
                link_bps = float(rates_bps[i])
                best_lvl = 0
                best_qoe = -1e9
                for lvl in range(SingleUserPlayer.NUM_BITRATES):
                    c_bits = user.VIDEO_BITRATES[lvl] * user.CHUNK_DURATION_SEC
                    tier = self._classify_tier(user.video_id, lvl, is_sbs)
                    if pass_idx == 0:
                        t_delay = 0.0
                        if tier == "MEC_Transcode":
                            t_delay = (c_bits / 8.0 * self.transcode_cpb) / self.mec_cpu_hz
                        elif tier == "Cloud":
                            t_delay = self.cloud_rtt_sec + c_bits / self.cloud_backhaul_bps
                    else:
                        n_tr = base_trans + (1 if tier == "MEC_Transcode" and tiers_curr[i] != "MEC_Transcode" else 0)
                        n_cl = base_cloud + (1 if tier == "Cloud" and tiers_curr[i] != "Cloud" else 0)
                        t_delay = 0.0
                        if tier == "MEC_Transcode":
                            t_delay = (c_bits / 8.0 * self.transcode_cpb) / (self.mec_cpu_hz / max(n_tr, 1))
                        elif tier == "Cloud":
                            t_delay = self.cloud_rtt_sec + c_bits / (self.cloud_backhaul_bps / max(n_cl, 1))
                    dl_sec = min(c_bits / max(link_bps, 1.0) + t_delay, user.MAX_BUFFER_SEC)
                    rebuf = max(0.0, dl_sec - user.buffer_sec)
                    qoe = user.get_qoe_components(lvl, rebuf)["net_qoe"]
                    if qoe > best_qoe:
                        best_qoe = qoe
                        best_lvl = lvl
                new_actions.append(best_lvl)
            actions = new_actions
        return actions

    def step(self, actions_per_user):
        # 1. Per-user OFDMA Shannon link rates and BS attachment flags
        link_rates_bps, sbs_attached = self.network_env.get_step_state(num_users=self.num_users)

        # 2. Tier resolution & shared MEC CPU / Cloud backhaul delays
        tiers = []
        chunk_bits_list = []
        for i, user in enumerate(self.users):
            lvl = int(actions_per_user[i])
            tier = self._classify_tier(user.video_id, lvl, bool(sbs_attached[i]))
            tiers.append(tier)
            chunk_bits_list.append(user.VIDEO_BITRATES[lvl] * user.CHUNK_DURATION_SEC)

        tier_delays = self._compute_tier_delays(tiers, chunk_bits_list)

        total_training_reward = 0.0
        total_net_qoe = 0.0
        total_quality_utility = 0.0
        total_rebuf_penalty = 0.0
        total_switch_penalty = 0.0
        step_rebuffering_seconds = 0.0
        user_rewards = []

        overestimations_kbps = []
        underestimations_kbps = []
        sq_errors_kbps2 = []
        switch_events = 0
        switch_mags_mbps = []
        trans_delays = []
        cloud_delays = []

        source_counts = {"Edge": 0, "MEC_Cache": 0, "MEC_Transcode": 0, "Cloud": 0}

        for i, user in enumerate(self.users):
            chosen_level = int(actions_per_user[i])
            chosen_bps = float(user.VIDEO_BITRATES[chosen_level])
            link_bps = float(link_rates_bps[i])
            tier = tiers[i]
            t_delay = float(tier_delays[i])
            c_bits = float(chunk_bits_list[i])

            source_counts[tier] += 1
            if tier == "MEC_Transcode":
                trans_delays.append(t_delay)
            elif tier == "Cloud":
                cloud_delays.append(t_delay)

            radio_dl_sec = c_bits / max(link_bps, 1.0)
            total_dl_sec = radio_dl_sec + t_delay
            effective_rate_bps = c_bits / max(total_dl_sec, 1e-6)

            user.current_download_rate_bps = effective_rate_bps

            # Track true switch rate & magnitude prior to updating last_bitrate_choice
            if user.step_count > 0:
                if chosen_level != user.last_bitrate_choice:
                    switch_events += 1
                prev_mbps = user.VIDEO_BITRATES[user.last_bitrate_choice] / 1_000_000.0
                switch_mags_mbps.append(abs(chosen_bps / 1_000_000.0 - prev_mbps))
            else:
                switch_mags_mbps.append(0.0)

            rebuffering_in_step = user.update_buffer_and_rebuff(total_dl_sec)
            step_rebuffering_seconds += rebuffering_in_step

            qoe_dict = user.get_qoe_components(chosen_level, rebuffering_in_step)
            user_rewards.append(qoe_dict["training_reward"])
            total_training_reward += qoe_dict["training_reward"]
            total_net_qoe += qoe_dict["net_qoe"]
            total_quality_utility += qoe_dict["quality_utility"]
            total_rebuf_penalty += qoe_dict["rebuf_penalty"]
            total_switch_penalty += qoe_dict["switch_penalty"]

            user.update_history(effective_rate_bps, user.buffer_sec, chosen_level)
            user.last_bitrate_choice = chosen_level
            user.step_count += 1

            # Over/under-estimation and squared error against user's allocated radio link rate
            diff_kbps = (chosen_bps - link_bps) / 1000.0
            sq_errors_kbps2.append(diff_kbps * diff_kbps)
            if diff_kbps > 0.0:
                overestimations_kbps.append(diff_kbps)
                underestimations_kbps.append(0.0)
            else:
                overestimations_kbps.append(0.0)
                underestimations_kbps.append(abs(diff_kbps))

        # Refresh observable cache-tier features for the next step's BS attachment
        self._refresh_cache_tier_features()
        next_global_state = self.get_global_state()

        # Backward-compatible aggregate MEC count alongside detailed split
        source_counts_with_mec = dict(source_counts)
        source_counts_with_mec["MEC"] = source_counts["MEC_Cache"] + source_counts["MEC_Transcode"]

        return next_global_state, total_training_reward, False, {
            "total_rebuffering_sec": step_rebuffering_seconds,
            "total_net_qoe": total_net_qoe / self.num_users,
            "quality_utility": total_quality_utility / self.num_users,
            "rebuf_penalty": total_rebuf_penalty / self.num_users,
            "switch_penalty": total_switch_penalty / self.num_users,
            "switch_rate": switch_events / self.num_users,
            "switch_magnitude_mbps": float(np.mean(switch_mags_mbps)),
            "squared_bitrate_error_kbps2": float(np.mean(sq_errors_kbps2)),
            "avg_overestimation_kbps": float(np.mean(overestimations_kbps)),
            "avg_underestimation_kbps": float(np.mean(underestimations_kbps)),
            "avg_link_rate_kbps": float(np.mean(link_rates_bps) / 1000.0),
            "avg_transcode_delay_sec": float(np.mean(trans_delays)) if trans_delays else 0.0,
            "avg_cloud_delay_sec": float(np.mean(cloud_delays)) if cloud_delays else 0.0,
            "source_counts": source_counts_with_mec,
            "source_counts_detailed": source_counts,
            "user_rewards": user_rewards,
        }
