# Forgot Password Implementation TODO

- [x] Update app.py: Add smtplib, random imports; add global otp_store dict; modify /forgetpassword POST to generate OTP, send email, store OTP, redirect to /verify_otp; add /verify_otp route; add /reset_password route.
- [x] Create templates/verify_otp.html: Form for entering OTP.
- [x] Create templates/reset_password.html: Form for entering new password.
- [ ] Test the flow (set up SMTP credentials if needed).
