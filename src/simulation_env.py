import numpy as np
import csv
from collections import deque

class NetworkEnvironment:
    """
    Loads and provides network throughput data from a trace file.
    """
    def __init__(self, trace_file):
        self.trace_file = trace_file
        self.trace = []
        self._load_trace()
        self.trace_index = 0
        self.trace_len = len(self.trace)
        
    def _load_trace(self):
        try:
            with open(self.trace_file, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if row:
                        # Trace in Mbps, convert to bits per second
                        self.trace.append(float(row[0]) * 1_000_000) 
            self.trace_len = len(self.trace)
            print(f"Loaded trace file: {self.trace_file} with {self.trace_len} entries.")
        except FileNotFoundError:
            print(f"Error: Trace file '{self.trace_file}' not found.")
            self.trace = np.random.uniform(5_000_000, 25_000_000, 1000).tolist()
            self.trace_len = len(self.trace)
            print("Using random fallback trace.")

    def get_throughput(self):
        """
        Get the network throughput for the current time step.
        Cycles through the trace file.
        """
        throughput = self.trace[self.trace_index]
        self.trace_index = (self.trace_index + 1) % self.trace_len
        return throughput


class SingleUserPlayer:
    """
    Simulates a single video player buffer and QoE metrics with history.
    """
    VIDEO_BITRATES = {
        0: 300_000,   # 300 kbps (Quality 0: 240p)
        1: 750_000,   # 750 kbps (Quality 1: 360p)
        2: 1_200_000, # 1.2 Mbps (Quality 2: 480p)
        3: 1_850_000, # 1.85 Mbps (Quality 3: 720p)
        4: 2_850_000, # 2.85 Mbps (Quality 4: 1080p)
        5: 4_300_000, # 4.3 Mbps (Quality 5: 1440p)
    }
    NUM_BITRATES = len(VIDEO_BITRATES)
    CHUNK_DURATION_SEC = 1.0  # 1 second chunks
    MAX_BUFFER_SEC = 15.0     # Max buffer length in seconds
    MIN_BUFFER_SEC = 2.0      # Minimum buffer before rebuffering

    HISTORY_LEN = 8 # Number of past observations to keep

    def __init__(self, user_id):
        self.user_id = user_id
        self.buffer_sec = self.MIN_BUFFER_SEC 
        self.total_rebuffering_sec = 0.0
        self.last_bitrate_choice = 0
        self.current_download_rate_bps = 0.0
        
        self.throughput_history = deque(np.zeros(self.HISTORY_LEN), maxlen=self.HISTORY_LEN)
        self.buffer_history = deque(np.zeros(self.HISTORY_LEN), maxlen=self.HISTORY_LEN)
        self.bitrate_choice_history = deque(np.zeros(self.HISTORY_LEN), maxlen=self.HISTORY_LEN)
        self.bitrate_options_normalized = np.array(
            [br / max(self.VIDEO_BITRATES.values()) for br in self.VIDEO_BITRATES.values()],
            dtype=np.float32
        )

    def get_state(self):
        """
        Returns normalized state for this specific user.
        """
        norm_buffer = self.buffer_sec / self.MAX_BUFFER_SEC
        norm_last_bitrate = self.last_bitrate_choice / (self.NUM_BITRATES - 1)
        
        norm_throughput_history = np.array(self.throughput_history) / max(self.VIDEO_BITRATES.values())
        norm_buffer_history = np.array(self.buffer_history) / self.MAX_BUFFER_SEC
        norm_bitrate_choice_history = np.array(self.bitrate_choice_history) / (self.NUM_BITRATES - 1)
        
        state = np.concatenate([
            [norm_buffer],
            [norm_last_bitrate],
            norm_throughput_history,
            norm_buffer_history,
            norm_bitrate_choice_history,
            self.bitrate_options_normalized
        ], dtype=np.float32)
        
        return state

    def get_qoe_components(self, chosen_bitrate_level, actual_downloaded_bitrate_bps, rebuffering_in_step):
        """
        Calculates individual QoE components strictly aligned with Eq. (1) in the paper:
        QoE = q(R) - alpha * T_stall - beta * |q(R) - q(R_prev)|
        """
        actual_bitrate_Mbps = actual_downloaded_bitrate_bps / 1_000_000.0
        chosen_bitrate_Mbps = self.VIDEO_BITRATES[chosen_bitrate_level] / 1_000_000.0
        last_bitrate_Mbps = self.VIDEO_BITRATES[self.last_bitrate_choice] / 1_000_000.0
        
        # QoE weights aligned with standard DASH literature (e.g. Pensieve / BOLA)
        ALPHA = 4.3   # Rebuffering stall penalty coefficient
        BETA  = 1.0   # Quality variation / switching penalty coefficient
        
        # Perceptual quality utility (linear utility in Mbps)
        quality_utility = actual_bitrate_Mbps
        
        # Rebuffering penalty
        rebuf_penalty = ALPHA * rebuffering_in_step
        
        # Switching penalty
        switch_penalty = BETA * abs(chosen_bitrate_Mbps - last_bitrate_Mbps)
        
        net_qoe = quality_utility - rebuf_penalty - switch_penalty
        
        # Training reward: scaled to provide steep gradient against stalls
        training_reward = (10.0 * quality_utility) - (100.0 * rebuffering_in_step) - (0.5 * switch_penalty)
        
        return {
            'quality_utility': quality_utility,
            'rebuf_penalty': rebuf_penalty,
            'switch_penalty': switch_penalty,
            'net_qoe': net_qoe,
            'training_reward': training_reward
        }

    def update_buffer_and_rebuff(self, download_duration_sec):
        """
        Updates the playback buffer and calculates rebuffering time.
        """
        rebuffering_in_step = 0.0
        if self.buffer_sec < download_duration_sec:
            rebuffering_in_step = download_duration_sec - self.buffer_sec
            self.total_rebuffering_sec += rebuffering_in_step
            self.buffer_sec = 0.0
        else:
            self.buffer_sec -= download_duration_sec
            
        self.buffer_sec += self.CHUNK_DURATION_SEC
        self.buffer_sec = min(self.buffer_sec, self.MAX_BUFFER_SEC)
        
        return rebuffering_in_step

    def update_history(self, actual_download_rate, current_buffer, chosen_bitrate_level):
        self.throughput_history.append(actual_download_rate)
        self.buffer_history.append(current_buffer)
        self.bitrate_choice_history.append(chosen_bitrate_level)


class MultiUserVideoEnvironment:
    """
    Central MEC Environment managing all active users, radio bandwidth allocation,
    and multi-tier caching (Edge Small Cell, MEC Server, Cloud Origin).
    """
    def __init__(self, network_env, num_users):
        self.network_env = network_env
        self.num_users = num_users
        self.users = [SingleUserPlayer(i) for i in range(num_users)]
        self.current_time = 0
        
        self.state_dim_per_user = self.users[0].get_state().shape[0]
        self.state_dim = self.state_dim_per_user * num_users
        self.action_dim_per_user = self.users[0].NUM_BITRATES

    def get_global_state(self):
        global_state_list = [user.get_state() for user in self.users]
        return np.concatenate(global_state_list)

    def step(self, actions_per_user):
        self.current_time += 1
        
        if len(actions_per_user) != self.num_users:
            raise ValueError(f"Expected actions for {self.num_users} users, got {len(actions_per_user)}")

        # 1. Total available cell throughput for this step
        total_available_throughput_bps = self.network_env.get_throughput()
        
        # 2. Demand bitrates
        demand_bitrates = [self.users[i].VIDEO_BITRATES[actions_per_user[i]] for i in range(self.num_users)]
        total_demand_bps = sum(demand_bitrates)
        
        actual_download_rates_bps = []
        if total_demand_bps > 0:
            for demand in demand_bitrates:
                share_of_total_demand = demand / total_demand_bps
                actual_rate = share_of_total_demand * total_available_throughput_bps
                actual_download_rates_bps.append(actual_rate)
        else:
            actual_download_rates_bps = [0.0] * self.num_users

        total_training_reward = 0.0
        total_net_qoe = 0.0
        total_quality_utility = 0.0
        total_rebuf_penalty = 0.0
        total_switch_penalty = 0.0
        step_rebuffering_seconds = 0.0
        user_rewards = []
        
        overestimations_kbps = []
        underestimations_kbps = []
        
        source_counts = {'Edge': 0, 'MEC': 0, 'Cloud': 0}

        for i, user in enumerate(self.users):
            chosen_bitrate_level = actions_per_user[i]
            chosen_bitrate_bps = user.VIDEO_BITRATES[chosen_bitrate_level]
            actual_download_rate = actual_download_rates_bps[i]
            
            # Streaming Source Determination based on Tier Caching:
            # - Levels 0-1 (Low / 240p-360p): Cached at Tier 2 SBS (Edge)
            # - Levels 2-3 (Medium / 480p-720p): Cached at Tier 3 Macro MEC
            # - Levels 4-5 (High / 1080p-1440p): Cloud origin retrieval / transcoding
            if chosen_bitrate_level <= 1:
                source_counts['Edge'] += 1
            elif chosen_bitrate_level <= 3:
                source_counts['MEC'] += 1
            else:
                source_counts['Cloud'] += 1

            chunk_size_bits = chosen_bitrate_bps * user.CHUNK_DURATION_SEC
            
            if actual_download_rate > 0:
                download_duration_sec = chunk_size_bits / actual_download_rate
            else:
                download_duration_sec = user.MAX_BUFFER_SEC
            
            user.current_download_rate_bps = actual_download_rate
            
            rebuffering_in_step = user.update_buffer_and_rebuff(download_duration_sec)
            step_rebuffering_seconds += rebuffering_in_step
            
            # QoE components calculation
            qoe_dict = user.get_qoe_components(chosen_bitrate_level, actual_download_rate, rebuffering_in_step)
            user_rewards.append(qoe_dict['training_reward'])
            total_training_reward += qoe_dict['training_reward']
            total_net_qoe += qoe_dict['net_qoe']
            total_quality_utility += qoe_dict['quality_utility']
            total_rebuf_penalty += qoe_dict['rebuf_penalty']
            total_switch_penalty += qoe_dict['switch_penalty']

            user.update_history(actual_download_rate, user.buffer_sec, user.last_bitrate_choice)
            user.last_bitrate_choice = chosen_bitrate_level
            
            # Overestimation & Underestimation against allocated bandwidth
            diff_bps = chosen_bitrate_bps - actual_download_rate
            if diff_bps > 0:
                overestimations_kbps.append(diff_bps / 1000.0)
                underestimations_kbps.append(0.0)
            else:
                overestimations_kbps.append(0.0)
                underestimations_kbps.append(abs(diff_bps) / 1000.0)
            
        next_global_state = self.get_global_state()
        done = False 
        
        return next_global_state, total_training_reward, done, {
            'total_rebuffering_sec': step_rebuffering_seconds,
            'total_net_qoe': total_net_qoe / self.num_users,
            'quality_utility': total_quality_utility / self.num_users,
            'rebuf_penalty': total_rebuf_penalty / self.num_users,
            'switch_penalty': total_switch_penalty / self.num_users,
            'avg_overestimation_kbps': np.mean(overestimations_kbps),
            'avg_underestimation_kbps': np.mean(underestimations_kbps),
            'source_counts': source_counts,
            'user_rewards': user_rewards
        }