from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import os
from model import AdvancedStockPredictor

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-this-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///stocks.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Database Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    predictions = db.relationship('Prediction', backref='user', lazy=True)
    watchlist = db.relationship('Watchlist', backref='user', lazy=True)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    ticker = db.Column(db.String(10), nullable=False)
    prediction_date = db.Column(db.DateTime, default=datetime.utcnow)
    current_price = db.Column(db.Float)
    predicted_price = db.Column(db.Float)
    actual_price = db.Column(db.Float, nullable=True)
    model_used = db.Column(db.String(50))
    accuracy = db.Column(db.Float, nullable=True)

class Watchlist(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    ticker = db.Column(db.String(10), nullable=False)
    added_date = db.Column(db.DateTime, default=datetime.utcnow)
    target_price = db.Column(db.Float, nullable=True)
    notes = db.Column(db.Text, nullable=True)

# Create tables
with app.app_context():
    db.create_all()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if not all([username, email, password, confirm_password]):
            flash('All fields are required', 'danger')
            return render_template('register.html')
        
        if password != confirm_password:
            flash('Passwords do not match', 'danger')
            return render_template('register.html')
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'danger')
            return render_template('register.html')
        
        if User.query.filter_by(username=username).first():
            flash('Username already taken', 'danger')
            return render_template('register.html')
        
        new_user = User(
            username=username,
            email=email,
            password=generate_password_hash(password)
        )
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        user = User.query.filter_by(email=email).first()
        
        if user and check_password_hash(user.password, password):
            login_user(user)
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    recent_predictions = Prediction.query.filter_by(user_id=current_user.id)\
        .order_by(Prediction.prediction_date.desc()).limit(5).all()
    watchlist = Watchlist.query.filter_by(user_id=current_user.id).all()
    
    return render_template('dashboard.html', 
                         username=current_user.username,
                         recent_predictions=recent_predictions,
                         watchlist=watchlist)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        data = request.get_json()
        ticker = data.get('ticker', 'AAPL').upper()
        days = int(data.get('days', 365))
        
        predictor = AdvancedStockPredictor(ticker)
        result = predictor.train_and_predict(days=days)
        
        prediction = Prediction(
            user_id=current_user.id,
            ticker=ticker,
            current_price=result['current_price'],
            predicted_price=result['next_day_prediction'],
            model_used=result['best_model']
        )
        db.session.add(prediction)
        db.session.commit()
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/watchlist/add', methods=['POST'])
@login_required
def add_to_watchlist():
    try:
        data = request.get_json()
        ticker = data.get('ticker', '').upper()
        target_price = data.get('target_price')
        notes = data.get('notes', '')
        
        existing = Watchlist.query.filter_by(
            user_id=current_user.id, 
            ticker=ticker
        ).first()
        
        if existing:
            return jsonify({'error': 'Stock already in watchlist'}), 400
        
        watchlist_item = Watchlist(
            user_id=current_user.id,
            ticker=ticker,
            target_price=target_price,
            notes=notes
        )
        db.session.add(watchlist_item)
        db.session.commit()
        
        return jsonify({'success': True, 'message': f'{ticker} added to watchlist'})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/watchlist/remove/<int:id>', methods=['DELETE'])
@login_required
def remove_from_watchlist(id):
    try:
        item = Watchlist.query.get(id)
        if item and item.user_id == current_user.id:
            db.session.delete(item)
            db.session.commit()
            return jsonify({'success': True})
        return jsonify({'error': 'Item not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)