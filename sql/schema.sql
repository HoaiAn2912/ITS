CREATE TABLE IF NOT EXISTS cameras (
 camera_id INT AUTO_INCREMENT PRIMARY KEY, camera_code VARCHAR(64) NOT NULL,
 dataset_source ENUM('archive_daytime','archive_nighttime','image_ds') NOT NULL,
 location_name VARCHAR(255), created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 UNIQUE KEY uq_camera_source (dataset_source,camera_code)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS images (
 image_id BIGINT AUTO_INCREMENT PRIMARY KEY, file_path VARCHAR(512) NOT NULL UNIQUE,
 file_name VARCHAR(255) NOT NULL, file_hash_sha256 CHAR(64) NOT NULL,
 dataset_source ENUM('archive_daytime','archive_nighttime','image_ds') NOT NULL,
 camera_id INT NOT NULL, base_frame_id VARCHAR(255) NOT NULL,
 is_augmented TINYINT(1) NOT NULL DEFAULT 0, is_representative TINYINT(1) NOT NULL DEFAULT 1,
 autolabel_done TINYINT(1) NOT NULL DEFAULT 0,
 lighting_condition ENUM('daytime','nighttime','unknown') NOT NULL,
 width INT, height INT, blur_score DOUBLE, brightness_mean DOUBLE,
 quality_status ENUM('valid','corrupt','blurry','duplicate','excluded') NOT NULL DEFAULT 'valid',
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 INDEX idx_source_quality(dataset_source,quality_status), INDEX idx_camera_base(camera_id,base_frame_id),
 INDEX idx_hash(file_hash_sha256), CONSTRAINT fk_image_camera FOREIGN KEY(camera_id) REFERENCES cameras(camera_id)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS vehicle_classes (
 class_id TINYINT PRIMARY KEY, class_name VARCHAR(32) NOT NULL UNIQUE, pcu_weight DOUBLE NOT NULL
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS vehicle_annotations (
 annotation_id BIGINT AUTO_INCREMENT PRIMARY KEY, image_id BIGINT NOT NULL, class_id TINYINT NOT NULL,
 x_center DOUBLE NOT NULL, y_center DOUBLE NOT NULL, width DOUBLE NOT NULL, height DOUBLE NOT NULL,
 confidence DOUBLE, source ENUM('yolo_archive','yolo_auto','manual') NOT NULL,
 is_valid TINYINT(1) NOT NULL DEFAULT 1, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 INDEX idx_ann_image(image_id), INDEX idx_ann_class(class_id),
 FOREIGN KEY(image_id) REFERENCES images(image_id) ON DELETE CASCADE,
 FOREIGN KEY(class_id) REFERENCES vehicle_classes(class_id)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS congestion_labels (
 label_id BIGINT AUTO_INCREMENT PRIMARY KEY, image_id BIGINT NOT NULL, rule_version VARCHAR(64) NOT NULL,
 motorbike_count INT NOT NULL DEFAULT 0, car_count INT NOT NULL DEFAULT 0,
 bus_count INT NOT NULL DEFAULT 0, truck_count INT NOT NULL DEFAULT 0,
 total_vehicles INT NOT NULL DEFAULT 0, pcu_score DOUBLE NOT NULL DEFAULT 0,
 bbox_area_ratio DOUBLE NOT NULL DEFAULT 0, congestion_binary TINYINT(1) NOT NULL,
 congestion_level TINYINT NOT NULL,
 label_source ENUM('rule_auto','manual_verified') NOT NULL DEFAULT 'rule_auto',
 verified_by VARCHAR(64), verified_at TIMESTAMP NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 UNIQUE KEY uq_label(image_id,rule_version), INDEX idx_label_rule_bin(rule_version,congestion_binary),
 FOREIGN KEY(image_id) REFERENCES images(image_id) ON DELETE CASCADE
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS dataset_splits (
 split_id BIGINT AUTO_INCREMENT PRIMARY KEY, split_version VARCHAR(64) NOT NULL, image_id BIGINT NOT NULL,
 split_name ENUM('train','val','test','external_test') NOT NULL,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 UNIQUE KEY uq_split(split_version,image_id), INDEX idx_split_name(split_version,split_name),
 FOREIGN KEY(image_id) REFERENCES images(image_id) ON DELETE CASCADE
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS model_experiments (
 experiment_id INT AUTO_INCREMENT PRIMARY KEY, experiment_name VARCHAR(128) NOT NULL,
 backbone VARCHAR(64) NOT NULL, split_version VARCHAR(64) NOT NULL,
 rule_version VARCHAR(64) NOT NULL, hyperparams_json JSON NOT NULL,
 eval_split VARCHAR(32) NOT NULL DEFAULT 'test', accuracy DOUBLE, recall_sensitivity DOUBLE,
 specificity DOUBLE, precision_score DOUBLE, f1_score DOUBLE, roc_auc DOUBLE,
 confusion_matrix_json JSON, breakdown_json JSON, checkpoint_path VARCHAR(512),
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;
