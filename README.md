# 🏦 Credit Card Default Risk Prediction

A machine learning application that predicts whether a credit card holder will default on their payment next month using an AdaBoost classifier. The model achieves **72% accuracy** and is deployed as a user-friendly web application.

🌐 **Live Demo:** [https://ashvitta07-default-credit.hf.space/](https://ashvitta07-default-credit.hf.space/)

## 📊 Project Overview

This project analyzes credit card payment behavior patterns to predict default risk. The model uses historical payment data, demographic information, and billing patterns to make predictions with high confidence.

### 🎯 Key Features

- **Real-time Prediction**: Instant risk assessment for credit card holders
- **High Accuracy**: 72% accuracy with AdaBoost ensemble learning
- **User-Friendly Interface**: Intuitive Gradio web interface
- **Comprehensive Analysis**: 23 features including payment history, demographics, and billing patterns
- **Risk Scoring**: Probability-based risk assessment with confidence levels

## 🔬 Data Science Workflow

### 1. **Data Exploration & Analysis**
- **Dataset**: UCI Credit Card Dataset (30,000 records, 24 features)
- **Target Variable**: `default.payment.next.month` (binary classification)
- **Feature Engineering**: Comprehensive analysis of payment patterns and demographic factors
- **Data Quality**: No missing values, outlier detection and treatment

### 2. **Data Preprocessing Pipeline**
- **Outlier Treatment**: IQR-based outlier clipping for numerical features
- **Class Imbalance**: Random OverSampling to balance default/non-default cases
- **Feature Transformation**: Yeo-Johnson Power Transformation for skewed distributions
- **Feature Scaling**: StandardScaler for numerical feature normalization

### 3. **Model Development**
- **Algorithm**: AdaBoost Classifier with Decision Tree base estimator
- **Hyperparameter Tuning**: GridSearchCV with 10-fold cross-validation
- **Best Parameters**: 
  - `n_estimators`: 200
  - `learning_rate`: 1.0
- **Performance Metrics**: 72% accuracy, balanced precision/recall

### 4. **Model Persistence**
- **Trained Model**: `best_ada_model.pkl`
- **Preprocessors**: `power_transformer.pkl`, `scaler.pkl`
- **Production Ready**: Optimized for deployment with joblib serialization

## 🚀 Application Features

### **Input Categories**

#### 👤 **Personal Information**
- **Credit Limit**: Amount of given credit in NT dollars
- **Gender**: Male/Female classification
- **Education Level**: Graduate School, University, High School, Others
- **Marital Status**: Married, Single, Others
- **Age**: Customer age in years

#### 💳 **Payment History (6 Months)**
- **Repayment Status**: Payment delay status (-1=pay duly, 1=delay 1 month, etc.)
- **Historical Patterns**: Analysis of payment behavior over time

#### 💰 **Financial Data**
- **Bill Statements**: Monthly bill amounts for 6 months
- **Payment Amounts**: Actual payments made each month
- **Financial Patterns**: Spending and payment behavior analysis

### **Output Results**
- **Risk Assessment**: High Risk (Default) or Low Risk (No Default)
- **Confidence Level**: Probability percentage of default risk
- **Real-time Prediction**: Instant results with model confidence

## 🛠️ Technical Implementation

### **Machine Learning Pipeline**
```python
# Data Preprocessing
1. Outlier Detection & Treatment (IQR method)
2. Class Balancing (RandomOverSampler)
3. Feature Transformation (Yeo-Johnson)
4. Feature Scaling (StandardScaler)

# Model Training
1. AdaBoost Classifier
2. GridSearchCV Optimization
3. Cross-validation (10-fold)
4. Model Persistence
```

### **Web Application Stack**
- **Framework**: Gradio for interactive web interface
- **Backend**: Python with scikit-learn
- **Deployment**: Hugging Face Spaces
- **Model Serving**: Real-time prediction API

## 📈 Model Performance

### **Training Results**
- **Accuracy**: 72% on test set
- **Precision**: 76% for default prediction
- **Recall**: 64% for default detection
- **F1-Score**: 70% balanced performance

### **Validation Metrics**
- **Cross-validation**: 10-fold stratified
- **Overfitting Check**: Consistent train/test performance
- **Confusion Matrix**: Balanced true positive/negative rates

## 🎯 Use Cases

### **Financial Institutions**
- **Credit Risk Assessment**: Pre-approval screening
- **Portfolio Management**: Risk-based customer segmentation
- **Regulatory Compliance**: Automated risk monitoring

### **Business Applications**
- **Customer Segmentation**: Risk-based marketing strategies
- **Fraud Prevention**: Early warning systems
- **Credit Scoring**: Automated decision making

## 🔧 Model Architecture

### **Ensemble Learning Approach**
- **Base Estimator**: Decision Tree (max_depth=2)
- **Boosting Method**: AdaBoost with 200 estimators
- **Learning Rate**: 1.0 for optimal convergence
- **Random State**: 42 for reproducibility

### **Feature Engineering**
- **23 Predictive Features**: Comprehensive customer profiling
- **Temporal Patterns**: 6-month payment history analysis
- **Demographic Factors**: Age, education, marital status
- **Financial Behavior**: Credit utilization and payment patterns

## 📊 Data Insights

### **Key Findings**
- **Payment Delays**: Strong predictor of default risk
- **Credit Utilization**: High utilization increases risk
- **Demographic Factors**: Age and education impact risk
- **Historical Patterns**: Consistent payment behavior reduces risk

### **Risk Factors**
- **High Risk Indicators**: Multiple payment delays, high credit utilization
- **Low Risk Indicators**: Consistent on-time payments, stable income patterns
- **Moderate Risk**: Mixed payment history, moderate credit usage

## 🌟 Project Highlights

- **Production-Ready**: Deployed web application with real-time predictions
- **High Performance**: 72% accuracy with balanced precision/recall
- **User-Friendly**: Intuitive interface for non-technical users
- **Scalable**: Modular design for easy feature additions
- **Robust**: Comprehensive error handling and validation

## 🔮 Future Enhancements

- **Feature Engineering**: Additional temporal and behavioral features
- **Model Ensemble**: Multiple algorithm combination
- **Real-time Updates**: Dynamic model retraining
- **API Integration**: RESTful API for external systems
- **Advanced Analytics**: Risk trend analysis and reporting

---

*This project demonstrates end-to-end machine learning workflow from data exploration to production deployment, showcasing practical applications of ensemble learning in financial risk assessment.*