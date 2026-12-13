CREATE TABLE IF NOT EXISTS videos (
 video_id BIGINT AUTO_INCREMENT PRIMARY KEY,
 file_path VARCHAR(512) NOT NULL UNIQUE,
 file_name VARCHAR(255) NOT NULL,
 file_hash_sha256 CHAR(64) NOT NULL,
 dataset_source VARCHAR(64) NOT NULL,
 camera_id INT NOT NULL,
 split_name ENUM('train','val','test','demo') NOT NULL DEFAULT 'test',
 preset VARCHAR(32) NOT NULL DEFAULT 'cctv',
 width INT NULL,
 height INT NULL,
 fps DOUBLE NULL,
 frame_count INT NULL,
 duration_sec DOUBLE NULL,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 INDEX idx_videos_split_source (split_name, dataset_source),
 INDEX idx_videos_hash (file_hash_sha256),
 CONSTRAINT fk_videos_camera FOREIGN KEY (camera_id) REFERENCES cameras(camera_id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS video_gt_segments (
 segment_id BIGINT AUTO_INCREMENT PRIMARY KEY,
 video_id BIGINT NOT NULL,
 start_sec DOUBLE NOT NULL,
 end_sec DOUBLE NOT NULL,
 congestion_level TINYINT NOT NULL,
 scenario VARCHAR(64) NOT NULL DEFAULT 'general',
 label_source ENUM('manual_verified','imported') NOT NULL DEFAULT 'imported',
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 UNIQUE KEY uq_video_gt_span (video_id, start_sec, end_sec),
 INDEX idx_video_gt_scenario (scenario, congestion_level),
 CONSTRAINT fk_gt_video FOREIGN KEY (video_id) REFERENCES videos(video_id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS video_timeline_metrics (
 metric_id BIGINT AUTO_INCREMENT PRIMARY KEY,
 job_id BIGINT NOT NULL,
 timestamp_sec DOUBLE NOT NULL,
 raw_level TINYINT NOT NULL,
 congestion_level TINYINT NOT NULL,
 avg_pcu DOUBLE NOT NULL DEFAULT 0,
 avg_occupancy DOUBLE NOT NULL DEFAULT 0,
 avg_speed_norm DOUBLE NOT NULL DEFAULT 0,
 stopped_ratio DOUBLE NOT NULL DEFAULT 0,
 flow_rate_per_min DOUBLE NOT NULL DEFAULT 0,
 INDEX idx_timeline_job_ts (job_id, timestamp_sec),
 CONSTRAINT fk_timeline_job FOREIGN KEY (job_id) REFERENCES inference_jobs(job_id) ON DELETE CASCADE
) ENGINE=InnoDB;
