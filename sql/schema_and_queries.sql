CREATE DATABASE IF NOT EXISTS steel_inspection;
USE steel_inspection;

CREATE TABLE IF NOT EXISTS predictions_log (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    image_id VARCHAR(128) NOT NULL,
    split_name ENUM('train', 'val', 'test') NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    temperature_used DOUBLE NOT NULL DEFAULT 1.0,
    predicted_class VARCHAR(64) NOT NULL,
    confidence DOUBLE NOT NULL,
    latency_ms DOUBLE NOT NULL,
    brightness_bin VARCHAR(32) NOT NULL,
    contrast_bin VARCHAR(32) NOT NULL,
    ground_truth VARCHAR(64) NULL,
    is_correct TINYINT(1) NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_model_split (model_name, split_name),
    INDEX idx_class_err (ground_truth, is_correct),
    INDEX idx_subgroups (brightness_bin, contrast_bin)
);

-- Class-wise error rate and average confidence
SELECT
    model_name,
    ground_truth,
    COUNT(*) AS total_samples,
    SUM(CASE WHEN is_correct = 0 THEN 1 ELSE 0 END) AS errors,
    ROUND(AVG(is_correct) * 100, 2) AS accuracy_pct,
    ROUND(AVG(confidence), 4) AS avg_confidence
FROM predictions_log
WHERE split_name = 'test' AND ground_truth IS NOT NULL
GROUP BY model_name, ground_truth
ORDER BY model_name, errors DESC;

-- Static subgroup error summary (brightness & contrast bins; NOT temporal drift)
SELECT
    model_name,
    brightness_bin,
    contrast_bin,
    COUNT(*) AS n_samples,
    ROUND((1 - AVG(is_correct)) * 100, 2) AS error_rate_pct,
    ROUND(AVG(confidence), 4) AS avg_confidence
FROM predictions_log
WHERE split_name = 'test' AND ground_truth IS NOT NULL
GROUP BY model_name, brightness_bin, contrast_bin
ORDER BY model_name, error_rate_pct DESC;