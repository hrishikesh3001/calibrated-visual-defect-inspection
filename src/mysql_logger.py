import os
import mysql.connector


def get_connection():
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DB", "steel_inspection"),
    )


def log_predictions(rows: list[tuple]):
    if not rows:
        return
    sql = """
    INSERT INTO predictions_log (
        image_id, split_name, model_name, model_version, temperature_used,
        predicted_class, confidence, latency_ms, brightness_bin, contrast_bin,
        ground_truth, is_correct
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.executemany(sql, rows)
        conn.commit()
    finally:
        conn.close()