import numpy as np
import json
import random
import math
from pathlib import Path

from scr.logger import setup_logger
logger = setup_logger("DatasetGenerator")

# ==========================================
# SIMULATION CONFIGURATION (From Proposed Paper)
# ==========================================
CONFIG = {
    "num_videos": 10,
    "video_duration_min": 10,  
    "chunk_duration_range": (4, 6),  # seconds
    "resolutions": ["240P", "360P", "480P", "720P", "1080P", "1440P"],  
    # Approximate YouTube bitrates (kbps) since paper cites standard YouTube values
    "bitrate_ladder_kbps": { 
        "240P": 400, 
        "360P": 750, 
        "480P": 1200, 
        "720P": 2500, 
        "1080P": 4500, 
        "1440P": 9000
    },
    "mbs_radius": 500,  # meters
    "num_sbs": 5,       
    "sbs_radius": 200,  # meters
    "zipf_parameter": 1.2, # Common value for Zipf-like distribution
    "buffer_max_size": 90, # seconds
    "num_users": 50,    # N users (Example value, adjustable)
}

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def generate_zipf_popularity(num_items, s=1.2):
    """
    Generates popularity probabilities based on Zipf's law.
    P_i = (1/i^s) / sum(1/j^s)
    """
    ranks = np.arange(1, num_items + 1)
    weights = 1 / np.power(ranks, s)
    probs = weights / np.sum(weights)
    return probs

def generate_topology():
    """
    Generates 1 MBS at (0,0) and 5 SBSs randomly placed within 500m.
    """
    topology = {
        "MBS": {"id": "MBS_1", "x": 0, "y": 0, "radius": CONFIG["mbs_radius"]},
        "SBS": []
    }
    
    # Place 5 SBSs randomly within the MBS coverage (avoiding exact center overlap)
    for i in range(CONFIG["num_sbs"]):
        angle = random.uniform(0, 2 * math.pi)
        # Random distance between 100m and 400m to spread them out
        r = random.uniform(100, CONFIG["mbs_radius"] - 100)
        x = r * math.cos(angle)
        y = r * math.sin(angle)
        topology["SBS"].append({"id": f"SBS_{i+1}", "x": x, "y": y, "radius": CONFIG["sbs_radius"]})
        
    return topology

def generate_videos(popularity_probs):
    """
    Generates 10 videos with random chunk sizes (4-6s) and assigned popularity.
    """
    videos = []
    for i in range(CONFIG["num_videos"]):
        duration_sec = CONFIG["video_duration_min"] * 60
        chunks = []
        current_time = 0
        chunk_id = 0
        
        while current_time < duration_sec:
            # Random chunk size
            size = random.uniform(CONFIG["chunk_duration_range"][0], CONFIG["chunk_duration_range"][1])
            if current_time + size > duration_sec:
                size = duration_sec - current_time
            
            chunks.append({
                "chunk_id": chunk_id,
                "duration": round(size, 2),
                "size_bits": {res: round(size * bitrate * 1000) for res, bitrate in CONFIG["bitrate_ladder_kbps"].items()}
            })
            current_time += size
            chunk_id += 1
            
        videos.append({
            "video_id": i,
            "popularity_score": float(popularity_probs[i]), # Store as float
            "total_chunks": len(chunks),
            "chunks": chunks
        })
    return videos

def generate_users(topology, videos):
    """
    Generates users (ECs) distributed via Poisson-like random placement.
    Assigns them a video based on Zipf popularity and a start time.
    """
    users = []
    video_indices = list(range(len(videos)))
    
    # FIX: Get probabilities and strictly normalize them to sum to 1.0
    pop_probs = np.array([v["popularity_score"] for v in videos])
    pop_probs = pop_probs / pop_probs.sum()
    
    for i in range(CONFIG["num_users"]):
        # 1. Location (Random within MBS area)
        angle = random.uniform(0, 2 * math.pi)
        r = math.sqrt(random.uniform(0, 1)) * CONFIG["mbs_radius"] 
        u_x = r * math.cos(angle)
        u_y = r * math.sin(angle)
        
        # 2. Select Video based on Popularity (Zipf)
        selected_vid_idx = np.random.choice(video_indices, p=pop_probs)
        selected_vid = videos[selected_vid_idx]
        
        # 3. Playback Start Behavior
        # 10% start from beginning, 90% start from random middle
        rand_prob = random.random()
        if rand_prob <= 0.10:
            start_chunk = 0
        else:
            start_chunk = random.randint(1, max(1, selected_vid["total_chunks"] - 10))
            
        users.append({
            "user_id": i,
            "location": {"x": round(u_x, 2), "y": round(u_y, 2)},
            "requested_video_id": selected_vid["video_id"],
            "start_chunk_index": start_chunk,
            "buffer_capacity": CONFIG["buffer_max_size"]
        })
        
    return users

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    logger.info("Generating Synthetic Dataset based on Naseh et al. (2025)...")
    
    # Generate Components
    popularity_distribution = generate_zipf_popularity(CONFIG["num_videos"], CONFIG["zipf_parameter"])
    topology_data = generate_topology()
    video_data = generate_videos(popularity_distribution)
    user_data = generate_users(topology_data, video_data)
    
    # Compile Full Dataset
    dataset = {
        "metadata": {
            "paper": "Deep Reinforcement Learning for Edge-DASH-Based Dynamic Video Streaming",
            "description": "Synthetic dataset reproducing Section IV simulation setup."
        },
        "config": CONFIG,
        "topology": topology_data,
        "videos": video_data,
        "users": user_data
    }
    
    # Define Path and Create Folders
    # Path relative to the project root
    output_path = Path("data/dataset/edge_dash_dataset.json")    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to file
    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=4)
        
    logger.info(f"Success! Dataset saved to '{output_path}'.")
    logger.info(f"Generated {len(video_data)} videos and {len(user_data)} users.")