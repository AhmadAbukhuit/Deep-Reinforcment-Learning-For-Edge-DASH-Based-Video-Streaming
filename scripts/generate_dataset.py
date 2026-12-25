import json
import math
import random
import sys
from pathlib import Path

import numpy as np

# Ensure repository root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.logger import setup_logger

logger = setup_logger("DatasetGenerator")

# ==========================================
# SIMULATION CONFIGURATION (Aligned with SingleUserPlayer & default_params.yaml)
# ==========================================
CONFIG = {
    "num_videos": 10,
    "video_duration_min": 10,
    "chunk_duration_range": (1.0, 1.0),  # 1.0 s chunks matching SingleUserPlayer
    "resolutions": ["240p", "360p", "480p", "720p", "1080p", "1440p"],
    "bitrate_ladder_kbps": {
        "240p": 300,
        "360p": 750,
        "480p": 1200,
        "720p": 1850,
        "1080p": 2850,
        "1440p": 4300,
    },
    "mbs_radius": 500,   # meters
    "num_sbs": 5,
    "sbs_radius": 200,   # meters
    "zipf_parameter": 1.2,
    "buffer_max_size": 15,  # seconds matching SingleUserPlayer.MAX_BUFFER_SEC
    "num_users": 50,
}


def generate_zipf_popularity(num_items, s=1.2):
    """Generates popularity probabilities based on Zipf's law."""
    ranks = np.arange(1, num_items + 1)
    weights = 1.0 / np.power(ranks, s)
    return weights / np.sum(weights)


def generate_topology():
    """Generates 1 MBS at (0,0) and 5 SBSs placed inside the [120, 380] m annulus."""
    topology = {
        "MBS": {"id": "MBS_1", "x": 0.0, "y": 0.0, "radius": CONFIG["mbs_radius"]},
        "SBS": [],
    }
    for i in range(CONFIG["num_sbs"]):
        angle = random.uniform(0.0, 2.0 * math.pi)
        r = random.uniform(120.0, CONFIG["mbs_radius"] - 120.0)
        topology["SBS"].append({
            "id": f"SBS_{i+1}",
            "x": round(r * math.cos(angle), 2),
            "y": round(r * math.sin(angle), 2),
            "radius": CONFIG["sbs_radius"],
        })
    return topology


def generate_videos(popularity_probs):
    """Generates 10 videos with 1.0 s chunks and Zipf popularity scores."""
    videos = []
    lo, hi = CONFIG["chunk_duration_range"]
    duration_sec = CONFIG["video_duration_min"] * 60
    for i in range(CONFIG["num_videos"]):
        chunks = []
        current_time = 0.0
        chunk_id = 0
        while current_time < duration_sec - 1e-9:
            size = lo if lo == hi else random.uniform(lo, hi)
            if current_time + size > duration_sec:
                size = duration_sec - current_time
            chunks.append({
                "chunk_id": chunk_id,
                "duration": round(size, 2),
                "size_bits": {
                    res: round(size * bitrate * 1000)
                    for res, bitrate in CONFIG["bitrate_ladder_kbps"].items()
                },
            })
            current_time += size
            chunk_id += 1
        videos.append({
            "video_id": i,
            "popularity_score": float(popularity_probs[i]),
            "total_chunks": len(chunks),
            "chunks": chunks,
        })
    return videos


def generate_users(topology, videos):
    """Generates users distributed uniformly in area within MBS coverage."""
    users = []
    video_indices = list(range(len(videos)))
    pop_probs = np.array([v["popularity_score"] for v in videos], dtype=np.float64)
    pop_probs = pop_probs / pop_probs.sum()

    for i in range(CONFIG["num_users"]):
        angle = random.uniform(0.0, 2.0 * math.pi)
        r = math.sqrt(random.uniform(0.0, 1.0)) * CONFIG["mbs_radius"]
        selected_vid = videos[int(np.random.choice(video_indices, p=pop_probs))]
        if random.random() <= 0.10:
            start_chunk = 0
        else:
            start_chunk = random.randint(1, max(1, selected_vid["total_chunks"] - 10))
        users.append({
            "user_id": i,
            "location": {"x": round(r * math.cos(angle), 2), "y": round(r * math.sin(angle), 2)},
            "requested_video_id": selected_vid["video_id"],
            "start_chunk_index": start_chunk,
            "buffer_capacity": CONFIG["buffer_max_size"],
        })
    return users


if __name__ == "__main__":
    logger.info("Generating Synthetic Dataset aligned with RL-Edge-DASH simulator...")
    popularity_distribution = generate_zipf_popularity(CONFIG["num_videos"], CONFIG["zipf_parameter"])
    topology_data = generate_topology()
    video_data = generate_videos(popularity_distribution)
    user_data = generate_users(topology_data, video_data)

    dataset = {
        "metadata": {
            "paper": "Robust and Lightweight Edge-DASH",
            "description": "Synthetic dataset aligned with src/simulation_env.py and config/default_params.yaml.",
        },
        "config": CONFIG,
        "topology": topology_data,
        "videos": video_data,
        "users": user_data,
    }

    output_path = Path("data/dataset/edge_dash_dataset.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=4)

    logger.info(f"Success! Dataset saved to '{output_path}'.")
    logger.info(f"Generated {len(video_data)} videos and {len(user_data)} users.")
