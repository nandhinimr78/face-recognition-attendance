import sqlite3
import pandas as pd
from datetime import datetime

DB_NAME = "attendance.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT UNIQUE,
            name TEXT
        )
    ''')
    # Create attendance table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            name TEXT,
            date TEXT,
            time TEXT,
            UNIQUE(user_id, date)
        )
    ''')
    conn.commit()
    conn.close()

def add_user(user_id, name):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO users (user_id, name) VALUES (?, ?)", (user_id, name))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def get_all_users():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT id, user_id, name FROM users")
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_user_by_id(user_id):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM users WHERE user_id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    return row[0] if row else None

def mark_attendance(user_id, name):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    
    try:
        cursor.execute('''
            INSERT INTO attendance (user_id, name, date, time)
            VALUES (?, ?, ?, ?)
        ''', (user_id, name, date_str, time_str))
        conn.commit()
        return True, time_str
    except sqlite3.IntegrityError:
        # Already marked for today
        return False, None
    finally:
        conn.close()

def get_attendance_logs(date_filter=None):
    conn = sqlite3.connect(DB_NAME)
    query = "SELECT user_id AS 'User ID', name AS 'Name', date AS 'Date', time AS 'Time' FROM attendance"
    if date_filter:
        query += f" WHERE date = '{date_filter}'"
    query += " ORDER BY date DESC, time DESC"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df
