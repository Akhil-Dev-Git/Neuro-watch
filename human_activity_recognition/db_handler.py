import sqlite3
import os
import random
import time

DB_PATH = 'neurowatch_auth.db'

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        cursor = conn.cursor()
        # Users Table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            phone TEXT NOT NULL,
            password TEXT NOT NULL,
            is_verified BOOLEAN DEFAULT 0
        )
        ''')
        # OTP Table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS otps (
            email TEXT PRIMARY KEY,
            otp TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        ''')
        # Uploads Table (for record keeping, though files are stored securely)
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_profiles (
            user_id INTEGER PRIMARY KEY,
            age INTEGER,
            height REAL,
            front_photo TEXT,
            back_photo TEXT,
            left_photo TEXT,
            right_photo TEXT,
            face_photo TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
        ''')

        # Health & Activity Stats Table (Dafit-style monitoring)
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS health_stats (
            user_id INTEGER,
            date TEXT,
            activity TEXT,
            duration_seconds REAL,
            calories_burned REAL,
            steps_count INTEGER DEFAULT 0,
            PRIMARY KEY (user_id, date, activity),
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
        ''')
        conn.commit()

def generate_and_store_otp(email):
    otp = str(random.randint(100000, 999999))
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('REPLACE INTO otps (email, otp, created_at) VALUES (?, ?, ?)', 
                       (email, otp, time.time()))
        conn.commit()
    return otp

def verify_otp(email, user_otp):
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT otp, created_at FROM otps WHERE email = ?', (email,))
        row = cursor.fetchone()
        if row and row['otp'] == user_otp:
            # Check expiration (e.g. 5 mins)
            if time.time() - row['created_at'] < 300:
                # Delete OTP
                cursor.execute('DELETE FROM otps WHERE email = ?', (email,))
                conn.commit()
                return True
    return False

def register_user(name, email, phone, password):
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            # User created, pending OTP verification (is_verified = 0)
            cursor.execute('INSERT INTO users (name, email, phone, password) VALUES (?, ?, ?, ?)', 
                           (name, email, phone, password))
            conn.commit()
            return True, "User registered successfully."
    except sqlite3.IntegrityError:
        return False, "Email already exists."

def set_user_verified(email):
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('UPDATE users SET is_verified = 1 WHERE email = ?', (email,))
        conn.commit()

def verify_login(email, password):
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE email = ? AND password = ?', (email, password))
        user = cursor.fetchone()
        if user:
            if user['is_verified']:
                return True, user
            return False, "Email not verified. Please verify your email via OTP."
        return False, "Invalid email or password."

def save_user_profile(user_id, age, height, photos_dict):
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('''
        REPLACE INTO user_profiles (user_id, age, height, front_photo, back_photo, left_photo, right_photo, face_photo)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (user_id, age, height, 
              photos_dict.get('front'), 
              photos_dict.get('back'),
              photos_dict.get('left'),
              photos_dict.get('right'),
              photos_dict.get('face')))
        conn.commit()

def has_profile(user_id):
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT 1 FROM user_profiles WHERE user_id = ?', (user_id,))
        return cursor.fetchone() is not None

def log_activity_duration(user_id, activity, duration_secs, calories, steps=0):
    """Logs activity data with UPSERT logic for the current day."""
    date = time.strftime("%Y-%m-%d")
    with get_db() as conn:
        cursor = conn.cursor()
        # UPSERT style for SQLite
        cursor.execute('''
        INSERT INTO health_stats (user_id, date, activity, duration_seconds, calories_burned, steps_count)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id, date, activity) DO UPDATE SET
            duration_seconds = duration_seconds + excluded.duration_seconds,
            calories_burned = calories_burned + excluded.calories_burned,
            steps_count = steps_count + excluded.steps_count
        ''', (user_id, date, activity, duration_secs, calories, steps))
        conn.commit()

def get_daily_stats(user_id):
    """Retrieves all activity stats for the current day for a user."""
    date = time.strftime("%Y-%m-%d")
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            SELECT activity, duration_seconds, calories_burned, steps_count 
            FROM health_stats 
            WHERE user_id = ? AND date = ?
        ''', (user_id, date))
        return [dict(row) for row in cursor.fetchall()]

def get_overall_summary(user_id):
    """Gets total daily stats: calories, active minutes, and steps."""
    date = time.strftime("%Y-%m-%d")
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            SELECT SUM(duration_seconds) as total_duration, 
                   SUM(calories_burned) as total_calories, 
                   SUM(steps_count) as total_steps
            FROM health_stats 
            WHERE user_id = ? AND date = ?
        ''', (user_id, date))
        row = cursor.fetchone()
        if row and row['total_duration'] is not None:
            return dict(row)
        return {"total_duration": 0, "total_calories": 0, "total_steps": 0}

# Initialize upon import
init_db()
