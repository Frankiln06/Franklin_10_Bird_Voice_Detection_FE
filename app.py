from flask import Flask, render_template, request, send_from_directory, redirect, url_for, jsonify, session
from prediction import modelPredict
import os
import pandas as pd
import hashlib
import math
import wave
import struct
import requests
from urllib.parse import quote_plus
import smtplib
from email.mime.text import MIMEText
import random

# Try importing Pillow for image hashing. If unavailable, we'll fallback to filename heuristics.
try:
    from PIL import Image
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False

app = Flask(__name__)
app.secret_key = "voice"

# Global store for OTPs (in production, use a database or Redis)
otp_store = {}


@app.route('/home')
def home():
    return render_template("prediction.html")


UPLOAD_FOLDER = 'static/uploaded'
# Add other allowed audio file extensions
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Directory to store uploaded images (from user) and generated/served audio for images
IMAGE_UPLOAD_FOLDER = 'static/uploaded_images'
IMAGE_DIR = 'static/Birds'
STATIC_AUDIO_DIR = 'static/audio'

os.makedirs(IMAGE_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_AUDIO_DIR, exist_ok=True)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def average_hash(image_path, hash_size=8):
    """Compute a simple average hash (aHash) for the image. Returns integer hash."""
    if not PIL_AVAILABLE:
        raise RuntimeError("Pillow is not available")
    image = Image.open(image_path).convert('L').resize((hash_size, hash_size), Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.ANTIALIAS)
    pixels = list(image.getdata())
    avg = sum(pixels) / len(pixels)
    bits = ''.join('1' if p > avg else '0' for p in pixels)
    return int(bits, 2)


def hamming_distance(a, b):
    x = a ^ b
    # count bits set
    return bin(x).count('1')


def generate_tone_wav(path, freq=440.0, duration=2.0, volume=0.3, sample_rate=44100):
    """Generate a simple sine-wave WAV file (16-bit PCM) at given path."""
    n_samples = int(sample_rate * duration)
    amplitude = int(32767 * volume)

    with wave.open(path, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 2 bytes for 16-bit audio
        wf.setframerate(sample_rate)

        for i in range(n_samples):
            t = float(i) / sample_rate
            sample = amplitude * math.sin(2 * math.pi * freq * t)
            wf.writeframes(struct.pack('<h', int(sample)))


def find_best_matching_bird(uploaded_image_path):
    """Try to match the uploaded image to one of the images in static/Birds.
    Returns (bird_name, bird_image_path) or (None, None) if no good match found."""
    # Build mapping: filename (without ext) -> full path
    candidates = []
    for fname in os.listdir(IMAGE_DIR):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            candidates.append(os.path.join(IMAGE_DIR, fname))

    # If PIL available, use aHash and hamming distance
    if PIL_AVAILABLE:
        try:
            uploaded_hash = average_hash(uploaded_image_path)
        except Exception:
            uploaded_hash = None

        best = (None, None, 9999)
        if uploaded_hash is not None:
            for c in candidates:
                try:
                    h = average_hash(c)
                    dist = hamming_distance(uploaded_hash, h)
                    if dist < best[2]:
                        best = (os.path.splitext(os.path.basename(c))[0], c, dist)
                except Exception:
                    continue

            # threshold: allow fairly close matches (this is heuristic)
            if best[0] is not None and best[2] <= 12:
                return best[0], best[1]

    # Fallback: try filename-based matching heuristics
    up_basename = os.path.splitext(os.path.basename(uploaded_image_path))[0].lower()
    for c in candidates:
        name = os.path.splitext(os.path.basename(c))[0].lower()
        if name in up_basename or up_basename in name:
            return os.path.splitext(os.path.basename(c))[0], c

    return None, None


def find_audio_file(bird_name, audio_dir):
    """Search for an audio file matching the bird name (case-insensitive, .wav or .mp3)."""
    for fname in os.listdir(audio_dir):
        name, ext = os.path.splitext(fname)
        if ext.lower() in ['.wav', '.mp3'] and name.lower() == bird_name.lower():
            return fname
    return None


def download_recording_for_bird(bird_name):
    """Attempt to download the first xeno-canto recording for bird_name.
    Returns the filename (basename) if downloaded, or None on failure.
    """
    try:
        q = quote_plus(bird_name)
        api_url = f'https://www.xeno-canto.org/api/2/recordings?query={q}'
        r = requests.get(api_url, timeout=20)
        r.raise_for_status()
        data = r.json()
        if 'recordings' not in data or len(data['recordings']) == 0:
            return None

        rec = data['recordings'][0]
        file_url = rec.get('file')
        if not file_url:
            return None
        if file_url.startswith('//'):
            file_url = 'https:' + file_url

        ext = os.path.splitext(file_url)[1].split('?')[0]
        if not ext:
            ext = '.mp3'
        out_name = f"{bird_name}{ext}"
        out_path = os.path.join(STATIC_AUDIO_DIR, out_name)

        # Download the recording
        with requests.get(file_url, stream=True, timeout=60) as s:
            s.raise_for_status()
            with open(out_path, 'wb') as f:
                for chunk in s.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

        return out_name
    except Exception:
        return None


@app.route('/predict', methods=['POST'])
def make_prediction():
    try:
        file_ip = request.files['file_']

        if file_ip and allowed_file(file_ip.filename):
            # Save the uploaded file to the 'static/uploaded' directory
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file_ip.filename)
            file_ip.save(file_path)

            # Assuming 'predict' is the correct function to use
            res = modelPredict(file_path)

            if res[0] == 'Acrocephalus':
                bird_img = "static/Birds/Acrocephalus.webp"
            elif res[0] == 'Bubo':
                bird_img = "static/Birds/Bubo.jpg"
            elif res[0] == 'Caprimulgus':
                bird_img = "static/Birds/Caprimulgus.jpg"
            elif res[0] == 'Cardinalis':
                bird_img = "static/Birds/Cardinalis.jpg"
            elif res[0] == 'Emberiza':
                bird_img = "static/Birds/Emberiza.jpeg"
            elif res[0] == 'Ficedula':
                bird_img = "static/Birds/Ficedula.jpeg"
            elif res[0] == 'Glaucidium':
                bird_img = "static/Birds/Glaucidium.jpeg"
            elif res[0] == 'Hippolais':
                bird_img = "static/Birds/Hippolais.jpg"
            elif res[0] == 'Melodia':
                bird_img = "static/Birds/Melodia.jpg"
            elif res[0] == 'Polyglottos':
                bird_img = "static/Birds/Polyglottos.jpeg"
            elif res[0] == 'Humming':
                bird_img = "static/Birds/Humming.jpg"
            
           

            wiki_url = f"https://en.wikipedia.org/wiki/{res[0].replace(' ', '_')}"
            return render_template('prediction.html', res=res[0], pro=res[1], b_img=bird_img, audio_path=file_ip.filename, wiki_url=wiki_url)
        else:
            return "Invalid file format. Please upload a valid audio file."
    except Exception as e:
        return render_template('prediction.html', msg=e)


@app.route('/image-to-audio', methods=['POST'])
def image_to_audio():
    try:
        file_ip = request.files['image_file']
        if not file_ip:
            return render_template('prediction.html', msg='No image uploaded')

        # Save uploaded image
        save_name = file_ip.filename
        save_path = os.path.join(IMAGE_UPLOAD_FOLDER, save_name)
        file_ip.save(save_path)

        # Try to match to existing bird images
        bird_name, bird_img_path = find_best_matching_bird(save_path)

        if bird_name is None:
            # No match found: infer bird name from uploaded filename and register the image into static/Birds.
            base = os.path.splitext(save_name)[0]
            # sanitize: keep letters/numbers/underscores
            sanitized = ''.join(c for c in base if c.isalnum() or c == '_')
            if not sanitized:
                return render_template('prediction.html', msg='Could not determine bird name from filename')

            bird_name = sanitized[0].upper() + sanitized[1:]
            # determine extension from uploaded file
            ext = os.path.splitext(save_name)[1].lower()
            if ext not in ['.png', '.jpg', '.jpeg', '.webp']:
                # default to jpg
                ext = '.jpg'

            target_img_name = f"{bird_name}{ext}"
            target_img_path = os.path.join(IMAGE_DIR, target_img_name)
            # move the uploaded file into static/Birds
            try:
                os.replace(save_path, target_img_path)
            except Exception:
                # fallback to copy
                from shutil import copyfile
                copyfile(save_path, target_img_path)

            # Attempt to download a real recording for this bird
            downloaded = download_recording_for_bird(bird_name)
            if not downloaded:
                # Generate a placeholder tone WAV if no recording found
                tone_filename = f"{bird_name}_tone.wav"
                tone_path = os.path.join(STATIC_AUDIO_DIR, tone_filename)
                generate_tone_wav(tone_path, freq=440.0, duration=2.0, volume=0.3, sample_rate=44100)
                audio_filename = tone_filename
            else:
                audio_filename = downloaded

            web_img = os.path.join('static', 'Birds', os.path.basename(target_img_path)).replace('\\', '/')
            return render_template('prediction.html', img_res=bird_name, img_audio=audio_filename, b_img=web_img)

        # Search for existing audio file (case-insensitive, .wav or .mp3)
        existing_audio = find_audio_file(bird_name, STATIC_AUDIO_DIR)
        if existing_audio:
            audio_path = os.path.join(STATIC_AUDIO_DIR, existing_audio)
        else:
            # If not found, attempt to download a real recording.
            downloaded = download_recording_for_bird(bird_name)
            if not downloaded:
                # Generate a placeholder tone WAV if no recording found
                tone_filename = f"{bird_name}_tone.wav"
                tone_path = os.path.join(STATIC_AUDIO_DIR, tone_filename)
                generate_tone_wav(tone_path, freq=440.0, duration=2.0, volume=0.3, sample_rate=44100)
                audio_path = tone_path
            else:
                audio_path = os.path.join(STATIC_AUDIO_DIR, downloaded)

        # Convert bird image path to relative web path
        web_img = os.path.join('static', 'Birds', os.path.basename(bird_img_path)).replace('\\', '/')

        wiki_url = f"https://en.wikipedia.org/wiki/{bird_name.replace(' ', '_')}"
        return render_template('prediction.html', img_res=bird_name, img_audio=os.path.basename(audio_path), b_img=web_img, wiki_url=wiki_url)
    except Exception as e:
        return render_template('prediction.html', msg=str(e))


@app.route('/fetch-audio', methods=['POST'])
def fetch_audio():
    """AJAX endpoint: fetch a recording from xeno-canto for given bird name and save to static/audio.
    Returns JSON: {success: bool, filename: str, message: str}
    """
    try:
        bird = request.form.get('bird') or (request.json and request.json.get('bird'))
        if not bird:
            return jsonify(success=False, message='No bird name provided')

        # Query xeno-canto API
        q = quote_plus(bird)
        api_url = f'https://www.xeno-canto.org/api/2/recordings?query={q}'
        r = requests.get(api_url, timeout=20)
        r.raise_for_status()
        data = r.json()
        if 'recordings' not in data or len(data['recordings']) == 0:
            return jsonify(success=False, message='No recordings found')

        rec = data['recordings'][0]
        file_url = rec.get('file')
        if not file_url:
            return jsonify(success=False, message='No file URL in recording')
        if file_url.startswith('//'):
            file_url = 'https:' + file_url

        ext = os.path.splitext(file_url)[1].split('?')[0]
        if not ext:
            ext = '.mp3'

        out_name = f"{bird}{ext}"
        out_path = os.path.join(STATIC_AUDIO_DIR, out_name)

        # Download the recording
        with requests.get(file_url, stream=True, timeout=60) as s:
            s.raise_for_status()
            with open(out_path, 'wb') as f:
                for chunk in s.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

        return jsonify(success=True, filename=out_name, message='Downloaded')
    except Exception as e:
        return jsonify(success=False, message=str(e))


@app.route('/play/<filename>')
def play_audio(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/', methods=['POST', 'GET'])
@app.route('/login', methods=['POST', 'GET'])
def login():
    if request.method == 'POST':
        email = request.form["email"]
        pwd = request.form["pwd"]

        users_df = pd.read_excel('user.xlsx')

        for index, row in users_df.iterrows():
            if row["email"] == email and row["password"] == pwd:

                return redirect(url_for('home'))

        error_message = 'Invalid email or password. Please try again.'
        return render_template('login.html', msg=error_message)

    else:
        return render_template('login.html')


@app.route('/register', methods=['POST', 'GET'])
def register():
    try:
        if request.method == 'POST':
            email = request.form['email']
            pwd = request.form['pwd']
            repwd = request.form['repwd']
            if pwd == repwd:  # Fix the comparison operator
                col_list = ["email", "password"]
                try:
                    # Try reading the existing file, if it exists
                    r1 = pd.read_excel('user.xlsx', usecols=col_list)
                except FileNotFoundError:
                    # If the file doesn't exist, create an empty DataFrame
                    r1 = pd.DataFrame(columns=col_list)

                new_row = {'email': email, 'password': pwd}
                r1 = r1.append(new_row, ignore_index=True)
                r1.to_excel('user.xlsx', index=False)
                print("Records created successfully")
                msg = 'Registration Successful. You can log in here.'
                return render_template('login.html', msg=msg)
            else:
                msg = 'Password and Re-enter password do not match.'
                return render_template('register.html', msg=msg)
        return render_template('register.html')
    except:
        return render_template('register.html', msg="Please Enter valid mail pattern like xyz@gmail.com")


@app.route('/password', methods=['POST', 'GET'])
def password():
    try:
        if request.method == 'POST':
            current_pass = request.form['current']
            new_pass = request.form['new']
            verify_pass = request.form['varify']
            r1 = pd.read_excel('user.xlsx')
            for index, row in r1.iterrows():
                if row["password"] == str(current_pass):
                    if new_pass == verify_pass:
                        r1.loc[index, "password"] = verify_pass
                        r1.to_excel("user.xlsx", index=False)
                        msg1 = 'Password changed successfully'
                        return render_template('password.html', msg=msg1)
                    else:
                        msg = 'Re-entered password is not matched'
                        return render_template('password.html', msg=msg)
            else:
                msg3 = 'Incorrect Password'
                return render_template('password.html', msg=msg3)
        return render_template('password.html')
    except Exception as e:
        return render_template('password.html', msg=e)


@app.route('/graphs')
def graphs():
    return render_template("graphs.html")


@app.route('/generated_graph')
def generated_graph():
    import plotly.graph_objects as go
    import plotly.io as pio
    import numpy as np

    graphs = []

    # Define class_labels locally since import failed
    class_labels = [
        'Acrocephalus',
        'Bubo',
        'Caprimulgus',
        'Cardinalis',
        'Emberiza',
        'Ficedula',
        'Glaucidium',
        'Hippolais',
        'Melodia',
        'Polyglottos'
    ]

    # Dummy data for demonstration (replace with real data if available)
    # Confusion Matrix
    cm = np.array([[50, 2, 1, 0, 0, 0, 0, 0, 0, 0],
                   [1, 48, 0, 1, 0, 0, 0, 0, 0, 0],
                   [0, 0, 45, 2, 1, 0, 0, 0, 0, 0],
                   [0, 0, 1, 47, 0, 1, 0, 0, 0, 0],
                   [0, 0, 0, 0, 49, 0, 1, 0, 0, 0],
                   [0, 0, 0, 1, 0, 46, 0, 1, 0, 0],
                   [0, 0, 0, 0, 1, 0, 48, 0, 1, 0],
                   [0, 0, 0, 0, 0, 1, 0, 47, 0, 1],
                   [0, 0, 0, 0, 0, 0, 1, 0, 48, 0],
                   [0, 0, 0, 0, 0, 0, 0, 1, 0, 49]])

    fig = go.Figure(data=go.Heatmap(z=cm, x=class_labels, y=class_labels, colorscale='Blues'))
    fig.update_layout(title='Confusion Matrix', xaxis_title='Predicted', yaxis_title='Actual')
    graphs.append(pio.to_html(fig, full_html=False))

    # Accuracy Plot
    epochs = list(range(1, 101))
    accuracy = [0.1 + 0.9 * (1 - np.exp(-0.05 * e)) for e in epochs]  # Dummy increasing accuracy
    fig = go.Figure(data=go.Scatter(x=epochs, y=accuracy, mode='lines'))
    fig.update_layout(title='Accuracy Plot', xaxis_title='Epoch', yaxis_title='Accuracy')
    graphs.append(pio.to_html(fig, full_html=False))

    # Loss Plot
    loss = [1.0 * np.exp(-0.05 * e) for e in epochs]  # Dummy decreasing loss
    fig = go.Figure(data=go.Scatter(x=epochs, y=loss, mode='lines'))
    fig.update_layout(title='Loss Plot', xaxis_title='Epoch', yaxis_title='Loss')
    graphs.append(pio.to_html(fig, full_html=False))



    # Artificial Neural Network Diagram (simplified)
    # Using a simple scatter plot to represent layers
    layers = ['Input', 'Hidden1', 'Hidden2', 'Output']
    x_pos = [0, 1, 2, 3]
    y_pos = [[0], [0, 1], [0, 1, 2], [0]]
    fig = go.Figure()
    for i, layer in enumerate(layers):
        fig.add_trace(go.Scatter(x=[x_pos[i]] * len(y_pos[i]), y=y_pos[i], mode='markers+text',
                                 text=[f'{layer} {j}' for j in range(len(y_pos[i]))],
                                 textposition="bottom center", name=layer))
    fig.update_layout(title='Artificial Neural Network Architecture', showlegend=False)
    graphs.append(pio.to_html(fig, full_html=False))

    # Second Confusion Matrix (duplicate as per request)
    graphs.append(pio.to_html(go.Figure(data=go.Heatmap(z=cm, x=class_labels, y=class_labels, colorscale='Reds')), full_html=False))

    return render_template("generated_graph.html", graphs=graphs)


@app.route('/logout')
def logout():
    return render_template("login.html")

def send_otp_email(email, otp):
    """Send OTP to the given email."""
    try:
        # Configure your SMTP server here (example: Gmail)
        smtp_server = 'smtp.gmail.com'
        smtp_port = 587
        sender_email = 'frankjog06@gmail.com'  # Provided email
        sender_password = 'lqhrkexxoiixkbwb'  # Provided app password

        msg = MIMEText(f'Your OTP for password reset is: {otp}')
        msg['Subject'] = 'Password Reset OTP'
        msg['From'] = sender_email
        msg['To'] = email

        server = smtplib.SMTP(smtp_server, smtp_port)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, email, msg.as_string())
        server.quit()
        return True
    except Exception as e:
        print(f"Email send failed: {e}")
        return False

@app.route('/forgetpassword', methods=['GET', 'POST'])
def forget_password():
    if request.method == 'POST':
        email = request.form['email']
        # Check if email exists in user.xlsx
        try:
            users_df = pd.read_excel('user.xlsx')
            if email not in users_df['email'].values:
                return render_template('forgetpassword.html', msg='Email not found.')
        except Exception as e:
            return render_template('forgetpassword.html', msg='Error reading user data.')

        # Generate OTP
        otp = ''.join(random.choices('0123456789', k=6))
        otp_store[email] = otp

        # Send email
        if send_otp_email(email, otp):
            session['reset_email'] = email
            return redirect(url_for('verify_otp'))
        else:
            return render_template('forgetpassword.html', msg='Failed to send email. Try again.')

    return render_template('forgetpassword.html')

@app.route('/verify_otp', methods=['GET', 'POST'])
def verify_otp():
    if 'reset_email' not in session:
        return redirect(url_for('forget_password'))

    email = session['reset_email']
    if request.method == 'POST':
        entered_otp = request.form['otp']
        if email in otp_store and otp_store[email] == entered_otp:
            del otp_store[email]  # Clear OTP after use
            return redirect(url_for('reset_password'))
        else:
            return render_template('verify_otp.html', msg='Invalid OTP.')

    return render_template('verify_otp.html')

@app.route('/reset_password', methods=['GET', 'POST'])
def reset_password():
    if 'reset_email' not in session:
        return redirect(url_for('forget_password'))

    email = session['reset_email']
    if request.method == 'POST':
        new_pass = request.form['new_pass']
        confirm_pass = request.form['confirm_pass']
        if new_pass != confirm_pass:
            return render_template('reset_password.html', msg='Passwords do not match.')

        # Update password in user.xlsx
        try:
            users_df = pd.read_excel('user.xlsx')
            users_df.loc[users_df['email'] == email, 'password'] = new_pass
            users_df.to_excel('user.xlsx', index=False)
            session.pop('reset_email', None)
            return render_template('login.html', msg='Password reset successful. Please log in.')
        except Exception as e:
            return render_template('reset_password.html', msg='Error updating password.')

    return render_template('reset_password.html')


if __name__ == '__main__':
    app.run(port=5890, debug=True)
