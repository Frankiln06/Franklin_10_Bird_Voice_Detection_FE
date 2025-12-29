from flask import Flask, render_template, request, send_from_directory, redirect, url_for
from prediction import modelPredict
import os
import pandas as pd

app = Flask(__name__)
app.secret_key = "voice"


@app.route('/home')
def home():
    return render_template("prediction.html")


UPLOAD_FOLDER = 'static/uploaded'
# Add other allowed audio file extensions
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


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


            return render_template('prediction.html', res=res[0], pro=res[1], b_img=bird_img, audio_path=file_ip.filename)
        else:
            return "Invalid file format. Please upload a valid audio file."
    except Exception as e:
        return render_template('prediction.html', msg=e)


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

            # --- Email validation (optional but better UX) ---
            import re
            if not re.match(r'^[\w\.-]+@[\w\.-]+\.\w+$', email):
                msg = 'Invalid email format. Please use something like xyz@gmail.com'
                return render_template('register.html', msg=msg)

            if pwd != repwd:
                msg = 'Password and Re-enter password do not match.'
                return render_template('register.html', msg=msg)

            col_list = ["email", "password"]
            try:
                # Load users if file exists
                r1 = pd.read_excel('user.xlsx', usecols=col_list)
            except FileNotFoundError:
                # If not, create new dataframe
                r1 = pd.DataFrame(columns=col_list)

            # --- Check duplicate email ---
            if email in r1['email'].values:
                msg = 'This email is already registered. Please log in.'
                return render_template('register.html', msg=msg)

            # Append new user
            new_row = {'email': email, 'password': pwd}
            r1 = pd.concat([r1, pd.DataFrame([new_row])], ignore_index=True)

            r1.to_excel('user.xlsx', index=False)
            print("Records created successfully")

            msg = 'Registration Successful ✅ You can log in now.'
            return render_template('login.html', msg=msg)

        return render_template('register.html')

    except Exception as e:
        # show the real error instead of a generic one
        return render_template('register.html', msg=f"Error: {e}")

@app.route('/password', methods=['POST', 'GET'])
def password():
    try:
        if request.method == 'POST':
            current_pass = request.form['current']
            new_pass = request.form['new']
            verify_pass = request.form['verify']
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


@app.route('/logout')
def logout():
    return render_template("login.html")


if __name__ == '__main__':
    app.run(port=5890, debug=True)
