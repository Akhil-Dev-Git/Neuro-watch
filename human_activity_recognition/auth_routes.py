import os
import smtplib
from email.message import EmailMessage
from functools import wraps
from flask import Blueprint, request, session, redirect, url_for, render_template_string, flash
from db_handler import (generate_and_store_otp, verify_otp, register_user, 
                        set_user_verified, verify_login, save_user_profile, has_profile)
from werkzeug.utils import secure_filename

# Blueprint setup
auth_bp = Blueprint('auth_bp', __name__)

UPLOAD_FOLDER = 'user_profiles'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Placeholder Admin Email
ADMIN_EMAIL = "tbtb19879@gmail.com"

# The app uses this email to send the messages securely to the admin!
SENDER_EMAIL = "tbtb19879@gmail.com"
APP_PASSWORD = "YOUR_16_DIGIT_APP_PASSWORD" # You must replace this with your Google App Password

def send_mock_email(to_email, subject, body, attachments=None):
    """
    Sends the real email through Google SMTP!
    """
    print(f"Attempting to send secure email to {to_email}...")
    try:
        msg = EmailMessage()
        msg['Subject'] = subject
        msg['From'] = SENDER_EMAIL
        msg['To'] = to_email
        msg.set_content(body)

        if attachments:
            import mimetypes
            for name, path in attachments.items():
                ctype, encoding = mimetypes.guess_type(path)
                if ctype is None or encoding is not None:
                    ctype = "application/octet-stream"
                maintype, subtype = ctype.split('/', 1)
                
                with open(path, 'rb') as fp:
                    file_data = fp.read()
                msg.add_attachment(file_data, maintype=maintype, subtype=subtype, filename=os.path.basename(path))

        # Note: 465 is the standard SSL port for Gmail.
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(SENDER_EMAIL, APP_PASSWORD)
            server.send_message(msg)
        print(f"SUCCESS: Secure Profile and OTP Email sent directly to {to_email}!")
        
    except smtplib.SMTPAuthenticationError:
        print(f"\n[ALERT] AUTHENTICATION ERROR: The email was NOT sent because 'APP_PASSWORD' needs your actual Google App Password.")
        print(f"[MOCK FALLBACK] To: {to_email} | Subject: {subject}\nBody: {body}\n")
    except Exception as e:
        print(f"Failed to send email: {e}")
        print(f"[MOCK FALLBACK] To: {to_email} | Subject: {subject}")

# ── AUTH DECORATOR ───────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('auth_bp.login'))
        return f(*args, **kwargs)
    return decorated_function

# ── HTML TEMPLATES ───────────────────────────────────────────
BASE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>NeuroWatch Authentication</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Inter', sans-serif; background: #080c14; color: #fff; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; }
        .card { background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(99, 179, 237, 0.12); padding: 40px; border-radius: 16px; width: 100%; max-width: 400px; box-shadow: 0 0 40px rgba(6,182,212,0.15); }
        h2 { text-align: center; color: #3b82f6; margin-bottom: 24px; }
        .form-group { margin-bottom: 16px; }
        label { display: block; font-size: 13px; color: #94a3b8; margin-bottom: 6px; }
        input[type="text"], input[type="email"], input[type="password"], input[type="number"], input[type="file"] { width: 100%; padding: 10px; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; color: #fff; box-sizing: border-box; }
        button { width: 100%; padding: 12px; background: linear-gradient(135deg, #3b82f6, #06b6d4); color: white; border: none; border-radius: 8px; font-weight: 600; cursor: pointer; transition: opacity 0.2s; margin-top: 10px; }
        button:hover { opacity: 0.9; }
        .flash { background: rgba(239, 68, 68, 0.15); border: 1px solid #ef4444; color: #ef4444; padding: 10px; border-radius: 8px; margin-bottom: 16px; font-size: 13px; text-align: center; }
        .flash.success { background: rgba(16, 185, 129, 0.15); border: 1px solid #10b981; color: #10b981; }
        .link { display: block; text-align: center; margin-top: 16px; color: #06b6d4; font-size: 13px; text-decoration: none; }
    </style>
</head>
<body>
    <div class="card">
        {% with messages = get_flashed_messages(with_categories=true) %}
          {% if messages %}
            {% for category, message in messages %}
              <div class="flash {{ category }}">{{ message }}</div>
            {% endfor %}
          {% endif %}
        {% endwith %}
        {% block content %}{% endblock %}
    </div>
</body>
</html>
"""

REGISTER_HTML = BASE_HTML.replace('{% block content %}{% endblock %}', """
<h2>Create Account</h2>
<form action="{{ url_for('auth_bp.register') }}" method="POST">
    <div class="form-group"><label>Full Name</label><input type="text" name="name" required></div>
    <div class="form-group"><label>Email Address</label><input type="email" name="email" required></div>
    <div class="form-group"><label>Phone Number</label><input type="text" name="phone" required></div>
    <div class="form-group"><label>Password</label><input type="password" name="password" required></div>
    <button type="submit">Sign Up</button>
</form>
<a href="{{ url_for('auth_bp.login') }}" class="link">Already have an account? Log In</a>
""")

OTP_HTML = BASE_HTML.replace('{% block content %}{% endblock %}', """
<h2>Verify Email</h2>
<p style="font-size: 13px; color: #94a3b8; text-align: center;">We sent a 6-digit OTP to your email. (Check server logs if mocked).</p>
<form action="{{ url_for('auth_bp.verify') }}" method="POST">
    <div class="form-group"><label>Enter OTP</label><input type="number" name="otp" required></div>
    <button type="submit">Verify & Login</button>
</form>
""")

LOGIN_HTML = BASE_HTML.replace('{% block content %}{% endblock %}', """
<h2>Welcome Back</h2>
<form action="{{ url_for('auth_bp.login') }}" method="POST">
    <div class="form-group"><label>Email Address</label><input type="email" name="email" required></div>
    <div class="form-group"><label>Password</label><input type="password" name="password" required></div>
    <button type="submit">Log In</button>
</form>
<a href="{{ url_for('auth_bp.register') }}" class="link">Don't have an account? Register</a>
""")

UPLOAD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <title>Profile Upload</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Inter', sans-serif; background: #080c14; color: #fff; padding: 40px; }
        .container { max-width: 600px; margin: 0 auto; background: rgba(15, 23, 42, 0.85); padding: 40px; border-radius: 16px; border: 1px solid rgba(99, 179, 237, 0.12); }
        h2 { color: #3b82f6; text-align: center; }
        p { color: #94a3b8; font-size: 14px; text-align: center; margin-bottom: 24px; }
        .form-group { margin-bottom: 20px; }
        label { display: block; margin-bottom: 8px; font-weight: 600; color: #e2e8f0; font-size: 14px; }
        input[type="number"], input[type="file"] { width: 100%; padding: 12px; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; color: #fff; box-sizing: border-box; }
        button { width: 100%; padding: 14px; background: #10b981; color: white; border: none; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 16px; margin-top: 10px; }
        button:hover { background: #059669; }
    </style>
</head>
<body>
    <div class="container">
        <h2>Complete Your Secure Profile</h2>
        <p>.</p>
        <form action="{{ url_for('auth_bp.upload_profile') }}" method="POST" enctype="multipart/form-data">
            <div class="form-group"><label>Age</label><input type="number" name="age" required></div>
            <div class="form-group"><label>Height (cm)</label><input type="number" name="height" required></div>
            <hr style="border: 1px solid #1e293b; margin: 30px 0;">
            <p>Upload 5 Full-Size Photos</p>
            <div class="form-group"><label>Front Photo</label><input type="file" name="front" accept="image/*" required></div>
            <div class="form-group"><label>Back Photo</label><input type="file" name="back" accept="image/*" required></div>
            <div class="form-group"><label>Left Side Photo</label><input type="file" name="left_side" accept="image/*" required></div>
            <div class="form-group"><label>Right Side Photo</label><input type="file" name="right_side" accept="image/*" required></div>
            <div class="form-group"><label>Face Close-Up</label><input type="file" name="face" accept="image/*" required></div>
            <button type="submit">Securely Submit & Continue to Dashboard</button>
        </form>
    </div>
</body>
</html>
"""

# ── ROUTES ───────────────────────────────────────────────────

@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        phone = request.form['phone']
        password = request.form['password']
        
        success, msg = register_user(name, email, phone, password)
        if success:
            otp = generate_and_store_otp(email)
            # Send the OTP directly mocked
            send_mock_email(
                to_email=email,
                subject="NeuroWatch Email Verification OTP",
                body=f"Hello {name},\n\nYour OTP for registration is: {otp}\n\nThis OTP will expire in 5 minutes."
            )
            session['pending_email'] = email
            return redirect(url_for('auth_bp.verify'))
        else:
            flash(msg, 'error')
            
    return render_template_string(REGISTER_HTML)


@auth_bp.route('/verify', methods=['GET', 'POST'])
def verify():
    if 'pending_email' not in session:
        return redirect(url_for('auth_bp.register'))
        
    if request.method == 'POST':
        email = session['pending_email']
        otp = request.form['otp']
        if verify_otp(email, otp):
            set_user_verified(email)
            session.pop('pending_email', None)
            flash("Email verified successfully! Please log in.", "success")
            return redirect(url_for('auth_bp.login'))
        else:
            flash("Invalid or expired OTP.", "error")
            
    return render_template_string(OTP_HTML)


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        success, res = verify_login(email, password)
        if success:
            session['user_id'] = res['id']
            session['user_name'] = res['name']
            
            # CHECK: If profile already exists, skip upload_profile and go straight to dashboard
            if has_profile(res['id']):
                session['profile_completed'] = True
                return redirect(url_for('index'))
            
            # New user or missing profile, direct to upload for admin security
            return redirect(url_for('auth_bp.upload_profile'))
        else:
            flash(res, 'error')
            
    return render_template_string(LOGIN_HTML)


@auth_bp.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('auth_bp.login'))


@auth_bp.route('/profile_upload', methods=['GET', 'POST'])
@login_required
def upload_profile():
    if request.method == 'POST':
        age = request.form['age']
        height = request.form['height']
        
        # Save files securely
        photo_keys = ['front', 'back', 'left_side', 'right_side', 'face']
        saved_files = {}
        for key in photo_keys:
            if key in request.files:
                file = request.files[key]
                if file.filename != '':
                    filename = secure_filename(f"{session['user_id']}_{key}_{file.filename}")
                    filepath = os.path.join(UPLOAD_FOLDER, filename)
                    file.save(filepath)
                    # Standardize keys for db_handler
                    db_key = key.split('_')[0] if '_' in key else key
                    saved_files[db_key] = filepath
                    
        # Update Database
        save_user_profile(session['user_id'], age, height, saved_files)
        
        # Dispatch secure email to Admin
        subject = f"SECURE PROFILE UPLOAD: User '{session['user_name']}'"
        body = f"Admin Alert: Profile update submitted.\n\nUser Name: {session['user_name']}\nAge: {age}\nHeight: {height}\n\nAttached are the 5 secure photos."
        send_mock_email(
            to_email=ADMIN_EMAIL, 
            subject=subject, 
            body=body, 
            attachments=saved_files
        )
        
        # Flag user as profile completed
        session['profile_completed'] = True
        return redirect(url_for('index')) # Return to the main dashboard
        
    return render_template_string(UPLOAD_HTML)
