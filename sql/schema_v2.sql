CREATE TABLE IF NOT EXISTS camera_rois (
 roi_id INT AUTO_INCREMENT PRIMARY KEY,
 camera_id INT NOT NULL,
 roi_name VARCHAR(64) NOT NULL DEFAULT 'default_road',
 polygon_json JSON NOT NULL,
 calibration_json JSON NULL,
 is_active TINYINT(1) NOT NULL DEFAULT 1,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 UNIQUE KEY uq_camera_roi_name (camera_id, roi_name),
 CONSTRAINT fk_roi_camera FOREIGN KEY (camera_id) REFERENCES cameras(camera_id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS inference_jobs (
 job_id BIGINT AUTO_INCREMENT PRIMARY KEY,
 input_type ENUM('image','video') NOT NULL,
 source_path VARCHAR(512) NOT NULL,
 camera_id INT NULL,
 model_version VARCHAR(128) NOT NULL,
 status ENUM('pending','running','completed','failed') NOT NULL DEFAULT 'pending',
 summary_json JSON NULL,
 output_media_path VARCHAR(512) NULL,
 error_message TEXT NULL,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 completed_at TIMESTAMP NULL,
 INDEX idx_jobs_type_status (input_type, status),
 CONSTRAINT fk_job_camera FOREIGN KEY (camera_id) REFERENCES cameras(camera_id) ON DELETE SET NULL
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS video_congestion_events (
 event_id BIGINT AUTO_INCREMENT PRIMARY KEY,
 job_id BIGINT NOT NULL,
 start_sec DOUBLE NOT NULL,
 end_sec DOUBLE NOT NULL,
 congestion_level TINYINT NOT NULL,
 avg_pcu DOUBLE NOT NULL DEFAULT 0,
 avg_occupancy DOUBLE NOT NULL DEFAULT 0,
 avg_speed_norm DOUBLE NOT NULL DEFAULT 0,
 stopped_ratio DOUBLE NOT NULL DEFAULT 0,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 INDEX idx_event_job (job_id),
 CONSTRAINT fk_event_job FOREIGN KEY (job_id) REFERENCES inference_jobs(job_id) ON DELETE CASCADE
) ENGINE=InnoDB;
