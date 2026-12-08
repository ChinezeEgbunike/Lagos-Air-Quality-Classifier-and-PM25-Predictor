# Lagos-Air-Quality-Classifier-and-PM25-Predictor
This project makes use of the Linear, RandomForest and XGBoost regressors and Logistic, RandomForest and XGBoost classifiers in order to classify air quality in Lagos into 4 different qualities and predict the amount of particulate matter (pm) in the atmosphere with a diameter of 2.5 micrometers (often seen in the data as pm25) in the next hour. The 4 categories I created were based on the EPA thresholds and categories (https://www.epa.gov/system/files/documents/2024-02/pm-naaqs-air-quality-index-fact-sheet.pdf). I combined Unhealthy, Very Unhealthy, and Hazardous into one category, assigned to the number 3.

Before creating any predictors or classifiers, I start by preprocessing my data, which just involved pivoting my data, forcing my data to have an hourly frequency and forward filling any short gaps that existed in my data. From there I engineered a total of 20 features. These features included lag features, rolling statistics (mean and standard deviation), time-based features, and weather-related features such as the interaction between temperature and relative humidity. Because RandomForest is a bagging algorithm and XGBoost is a boosting algorithm, each of these algorithms can benefit from different features (e.g. lagging features and rolling statistics). So I allowed each RandomForest and XGBoost classifier and regressor to pick the best 9 features for it in order to compare which features each model decided to choose. Logistic Regression and Linear Regression use all 20 features.

For the regression models, I used Linear Regression as a baseline to compare against the more complex RandomForest and XGBoost algorithms. Linear Regression attempts to model the relationship between the features and the target variable by fitting a linear equation to the data. Unlike RandomForest and XGBoost, it does not rely on decision trees or feature selection. It uses all 20 engineered features to predict the PM2.5 concentration in the next hour. For the XGBoost regressor, I adjusted the learning rate to be 0.05 instead of 0.1 and used 500 trees instead of 100. The lower learning rate makes training more stable and can decrease the likelihood of overfitting. The higher amount of trees gives the XGBoost regressor more opportunities to learn the patterns of the data. For all three regressors, I used TimeSeriesSplit cross validation because it respects time order and reflects real-world forecasting. I used a total of 5 folds for each regressor. Linear Regression was also evaluated using the same five-fold cross-validation approach, allowing me to compare its performance across different time periods with the tree-based models.

For the RandomForest regressor, fold 5 had a much higher root mean squared error (RMSE) than the other 4 folds. When I printed information related to each of the folds (min, max, std, etc.), I saw that fold 5 had a significantly higher standard deviation and also contained the maximum value given that it was the last fold. I also think the last time period likely had more spikes, meaning that the amount of PM2.5 wasn't as stable. For the XGBoost regressor, folds 1 and 5 were the two folds with much higher RMSE. For fold 1, this is likely a result of XGBoost not doing as well with small amounts of data, and since cross-validation makes it a point to only train on past data, you are training on the least amount of data in the first fold. For fold 5, the presence of spikes also likely contributed to a higher RMSE. Linear Regression also experienced a higher RMSE in fold 5, suggesting that the final time period was more difficult for all three models to predict. In order to somewhat address these high prediction errors, I log transformed the target variable, which is the amount of PM2.5 in the air an hour later. I used log1p to transform the target before training and expm1 to convert the predictions back to the original PM2.5 scale. Although the R² values were lower than they might have been without the transformation, ultimately it helped reduce the influence of large PM2.5 spikes during training.

For the classifiers, I wanted to ensure that there wasn't an overpredicting of classes that were more popular. Because of this I assigned weights to each of the 4 air quality categories based on their frequency in the data. For Logistic Regression, I used class_weight='balanced', which automatically adjusts class weights based on their frequency. I also standardized the features using StandardScaler because Logistic Regression is sensitive to differences in feature scales. For RandomForest, I used class_weight='balanced_subsample', while for XGBoost I calculated sample weights based on the inverse frequency of each class. This helped the models account for less popular classes, particularly the last class labeled number 3. However, the recall was significantly lower for class 3 in the RandomForest classifier, which is likely a result of class 3 representing rare and extreme cases of pollution spikes. Since the RandomForest classifier prioritizes minimizing impurity, it may be more conservative when predicting class 3, resulting in high precision but low recall.

Results for Linear Regression:

MAE: 10.784790713081605
RMSE: 16.828189158253235
Adjusted r^2 value: 0.3537681750590215

Results for Random Forest Regressor:

MAE: 12.70
RMSE: 19.55
Adjusted r^2 value: 0.212

Results for XGBoost Regressor:

MAE: 14.177
RMSE: 20.89
Adjusted r^2 value: 0.0996

Logistic Regression Classification Report
              precision    recall  f1-score   support

           0       0.46      0.58      0.51        19
           1       0.73      0.67      0.70        72
           2       0.24      0.24      0.24        17
           3       0.33      0.35      0.34        17

    accuracy                           0.55       125
   macro avg       0.44      0.46      0.45       125
weighted avg       0.57      0.55      0.56       125

Random Forest Classification Report
              precision    recall  f1-score   support

           0       0.16      0.21      0.18        19
           1       0.55      0.64      0.59        72
           2       0.25      0.18      0.21        17
           3       0.80      0.24      0.36        17

    accuracy                           0.46       125
   macro avg       0.44      0.32      0.34       125
weighted avg       0.49      0.46      0.45       125


XGBoost Classification Report
              precision    recall  f1-score   support

           0       0.31      0.42      0.36        19
           1       0.59      0.62      0.61        72
           2       0.07      0.06      0.06        17
           3       0.75      0.35      0.48        17

    accuracy                           0.48       125
   macro avg       0.43      0.36      0.38       125
weighted avg       0.50      0.48      0.48       125


The Lagos.csv is the data that I used for this project.

overiew of the project
high-level overview of system design
going into each directory, explaining what it is for
setup guide

