import numpy as np
import csv
import random
from collections import deque # For history buffers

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
                        # Assuming trace is in Mbps, convert to bits per second
                        self.trace.append(float(row[0]) * 1_000_000) 
            self.trace_len = len(self.trace)
            print(f"Loaded trace file: {self.trace_file} with {self.trace_len} entries.")
        except FileNotFoundError:
            print(f"Error: Trace file '{self.trace_file}' not found.")
            # Fallback to a default trace if file not found
            self.trace = np.random.uniform(500_000, 5_000_000, 1000).tolist()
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
    # All bitrates are in bits per second
    VIDEO_BITRATES = {
        0: 300_000,   # 300 kbps (Quality 0)
        1: 750_000,   # 750 kbps (Quality 1)
        2: 1_200_000, # 1.2 Mbps (Quality 2)
        3: 1_850_000, # 1.85 Mbps (Quality 3)
        4: 2_850_000, # 2.85 Mbps (Quality 4)
        5: 4_300_000, # 4.3 Mbps (Quality 5)
    }
    NUM_BITRATES = len(VIDEO_BITRATES)
    CHUNK_DURATION_SEC = 1.0  # Each chunk is 1 second of video
    MAX_BUFFER_SEC = 10.0     # Max buffer length in seconds
    MIN_BUFFER_SEC = 2.0      # Minimum buffer before rebuffering (keeping your recent change)

    # History buffer parameters
    HISTORY_LEN = 8 # Number of past observations to keep (e.g., last 8 chunks)

    def __init__(self, user_id):
        self.user_id = user_id
        # Initialize buffer to MIN_BUFFER_SEC or a slightly higher safe value
        # Keeping this at MIN_BUFFER_SEC = 2.0 as per your last code.
        self.buffer_sec = self.MIN_BUFFER_SEC 
        self.total_rebuffering_sec = 0.0
        self.last_bitrate_choice = 0 # stores the level 0-5
        self.current_download_rate_bps = 0 # What we actually got from the network for the last chunk
        
        # History buffers (deque automatically handles maxlen)
        self.throughput_history = deque(np.zeros(self.HISTORY_LEN), maxlen=self.HISTORY_LEN)
        self.buffer_history = deque(np.zeros(self.HISTORY_LEN), maxlen=self.HISTORY_LEN)
        self.bitrate_choice_history = deque(np.zeros(self.HISTORY_LEN), maxlen=self.HISTORY_LEN)
        self.bitrate_options_normalized = np.array([br / max(self.VIDEO_BITRATES.values()) for br in self.VIDEO_BITRATES.values()], dtype=np.float32)

    def get_state(self):
        """
        Returns the current state for this specific user, including history.
        """
        # Normalize current buffer and bitrate choice
        norm_buffer = self.buffer_sec / self.MAX_BUFFER_SEC
        norm_last_bitrate = self.last_bitrate_choice / (self.NUM_BITRATES - 1)
        
        # Normalize history values
        norm_throughput_history = np.array(self.throughput_history) / max(self.VIDEO_BITRATES.values()) # Using max bitrate as rough upper bound
        norm_buffer_history = np.array(self.buffer_history) / self.MAX_BUFFER_SEC
        norm_bitrate_choice_history = np.array(self.bitrate_choice_history) / (self.NUM_BITRATES - 1)
        
        state = np.concatenate([
            [norm_buffer],
            [norm_last_bitrate],
            norm_throughput_history,
            norm_buffer_history,
            norm_bitrate_choice_history,
            self.bitrate_options_normalized # Include available bitrate options
        ], dtype=np.float32)
        
        return state
        
    def get_reward(self, chosen_bitrate_level, actual_downloaded_bitrate_bps, rebuffering_in_step):
        """
        Calculate QoE reward based on bitrate, rebuffering, and smoothness.
        Adjusted weights based on common DRL-based ABR research (e.g., Pensieve-like).
        The bitrate reward is now based on *actual downloaded bitrate*.
        """
        # Convert to Mbps for reward calculation
        actual_bitrate_Mbps = actual_downloaded_bitrate_bps / 1_000_000.0
        chosen_bitrate_Mbps = self.VIDEO_BITRATES[chosen_bitrate_level] / 1_000_000.0
        last_bitrate_Mbps = self.VIDEO_BITRATES[self.last_bitrate_choice] / 1_000_000.0
        
        # --- Adjusted Weights for better learning ---
        # Significantly increase bitrate reward to incentivize quality
        R_BITRATE_WEIGHT = 10.0 
        # Make rebuffering a MASSIVE penalty to force agent to avoid it at all costs
        R_REBUFFER_PENALTY_WEIGHT = 100.0 
        # Moderate penalty for switching, allowing some flexibility but still discouraging rapid, large changes
        R_SMOOTHNESS_PENALTY_WEIGHT = 0.5 
        
        reward = R_BITRATE_WEIGHT * actual_bitrate_Mbps
        
        # Penalize for rebuffering
        reward -= R_REBUFFER_PENALTY_WEIGHT * rebuffering_in_step 
        
        # Penalize for bitrate switching
        if self.last_bitrate_choice != chosen_bitrate_level:
            reward -= R_SMOOTHNESS_PENALTY_WEIGHT * abs(chosen_bitrate_Mbps - last_bitrate_Mbps)
        
        return reward

    def update_buffer_and_rebuff(self, download_duration_sec, current_time):
        """
        Updates the buffer after a download, accounting for playback during download.
        And calculates rebuffering for this step.
        
        THIS IS THE CORRECTED LOGIC.
        """
        
        # download_duration_sec is the wall-clock time that passes
        # while the chunk is downloading.
        
        # During this time, the player tries to consume 'download_duration_sec' 
        # worth of video from its buffer.
        
        rebuffering_in_step = 0.0
        
        if self.buffer_sec < download_duration_sec:
            # Not enough buffer! A stall occurs.
            rebuffering_in_step = download_duration_sec - self.buffer_sec
            self.total_rebuffering_sec += rebuffering_in_step
            
            # The buffer is completely drained.
            self.buffer_sec = 0.0
        else:
            # No stall, just consume the buffer.
            self.buffer_sec -= download_duration_sec
            
        # At the end of the download, the new 1.0s chunk is added to the buffer.
        self.buffer_sec += self.CHUNK_DURATION_SEC
        
        # Cap the buffer
        self.buffer_sec = min(self.buffer_sec, self.MAX_BUFFER_SEC)
        
        return rebuffering_in_step

    def update_history(self, actual_download_rate, current_buffer, chosen_bitrate_level):
        """
        Updates the history buffers for this user.
        """
        self.throughput_history.append(actual_download_rate)
        self.buffer_history.append(current_buffer)
        self.bitrate_choice_history.append(chosen_bitrate_level)

class MultiUserVideoEnvironment:
    """
    Manages multiple SingleUserPlayer instances and interacts with the NetworkEnvironment.
    This environment represents the central controller.
    """
    def __init__(self, network_env, num_users):
        self.network_env = network_env
        self.num_users = num_users
        self.users = [SingleUserPlayer(i) for i in range(num_users)]
        self.current_time = 0 # Simulate time in steps
        
        # Calculate state_dim based on the new get_state() method
        # It's crucial this matches what SingleUserPlayer.get_state() returns
        self.state_dim_per_user = self.users[0].get_state().shape[0]
        self.state_dim = self.state_dim_per_user * num_users
        
        self.action_dim_per_user = self.users[0].NUM_BITRATES

    def get_global_state(self):
        """
        Aggregates states from all users to form the global state for the DRL agent.
        """
        global_state_list = []
        for user in self.users:
            global_state_list.append(user.get_state())
        return np.concatenate(global_state_list)

    def step(self, actions_per_user):
        """
        Performs one simulation step:
        1. Gets network throughput.
        2. Distributes bandwidth among users (simplified).
        3. Users download their chosen chunk.
        4. Users play a chunk.
        5. Calculates total reward and next state.
        """
        self.current_time += 1
        
        if len(actions_per_user) != self.num_users:
            raise ValueError(f"Expected actions for {self.num_users} users, got {len(actions_per_user)}")

        # 1. Get total available throughput for this step
        total_available_throughput_bps = self.network_env.get_throughput()
        
        # 2. Distribute bandwidth (simplified: equal share based on demand, capped by total)
        demand_bitrates = [self.users[i].VIDEO_BITRATES[actions_per_user[i]] for i in range(self.num_users)]
        total_demand_bps = sum(demand_bitrates)
        
        actual_download_rates_bps = []
        if total_demand_bps > 0: # Avoid division by zero
            # Distribute proportionally to demand, up to the total available throughput
            for demand in demand_bitrates:
                share_of_total_demand = demand / total_demand_bps
                actual_rate = share_of_total_demand * total_available_throughput_bps
                actual_download_rates_bps.append(actual_rate)
        else:
            # If no demand, no download
            actual_download_rates_bps = [0.0] * self.num_users

        total_reward = 0.0
        step_bitrate_errors = [] # To track bitrate error for logging
        step_rebuffering_seconds = 0.0 # To track total rebuffering

        # 3 & 4. Each user downloads and plays
        for i, user in enumerate(self.users):
            chosen_bitrate_level = actions_per_user[i]
            chosen_bitrate_bps = user.VIDEO_BITRATES[chosen_bitrate_level]
            actual_download_rate = actual_download_rates_bps[i]
            
            # The chunk size is based on the CHOSEN bitrate level, not necessarily the downloaded rate
            chunk_size_bits = chosen_bitrate_bps * user.CHUNK_DURATION_SEC
            
            # Calculate download duration based on *actual* download rate
            if actual_download_rate > 0:
                download_duration_sec = chunk_size_bits / actual_download_rate
            else:
                download_duration_sec = user.MAX_BUFFER_SEC # Effectively a stall if no throughput
            
            user.current_download_rate_bps = actual_download_rate # Update for state and reward
            
            # Update buffer and get rebuffering for this step
            rebuffering_in_step = user.update_buffer_and_rebuff(download_duration_sec, self.current_time)
            step_rebuffering_seconds += rebuffering_in_step
            
            # Calculate user's reward using *actual_download_rate* for bitrate component
            user_reward = user.get_reward(chosen_bitrate_level, actual_download_rate, rebuffering_in_step)
            total_reward += user_reward

            # Update history BEFORE updating last_bitrate_choice for the next step's smoothness calculation
            user.update_history(actual_download_rate, user.buffer_sec, user.last_bitrate_choice)
            
            # Update last bitrate choice for next step's smoothness calculation
            user.last_bitrate_choice = chosen_bitrate_level
            
            # Calculate bitrate error for this user this step
            step_bitrate_errors.append(abs(chosen_bitrate_bps - actual_download_rate))
            
        # 5. Get next global state
        next_global_state = self.get_global_state()
        
        done = False 
        
        avg_step_bitrate_error = np.mean(step_bitrate_errors) if step_bitrate_errors else 0
        
        return next_global_state, total_reward, done, {
            'avg_bitrate_error': avg_step_bitrate_error,
            'total_rebuffering_sec': step_rebuffering_seconds
        }