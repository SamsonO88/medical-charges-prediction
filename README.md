## Medical Charges Prediction
We need to predict the medical charges for an insurance company using
Linear regression. A dataset called insurance is provided.
### Problem Statement
Using the medical charges historical data, we aim to predict a patient's medical charges.
### Objectives
a. Find the summary statistics of the variable charges in the dataset
b. Display a table that contains the number of people in each region
c. Visualize the relationship among all features using a scatterplot matrix
d. Train a model on the data
e. Evaluate the model performance
f. Improve the model performance by Adding nonlinear relationship (Hint
consider only age as input)
### Project Structure
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── notebooks/
    ├── src/
    │   ├── train.py
    │   └── evaluate.py
    ├── models/
    ├── reports/
    │   └── figures/
    ├── requirements.txt
    ├── README.md
    └── .gitignore


Installation
### Clone repository
git clone git@github.com:SamsonO88/medical-charges-prediction.git

### Navigate into project
cd medical-charges-prediction

### Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

### Install dependencies
pip install -r requirements.txt

### Evaluation Metrics
Metrics used: 
    1) MAE
    2) RMSE
    3) R2 Score

### Key Insights
1. The average charges is 13279.12. The maximum charge is 63770.43, while the least charge is 1121.87.

2. South east has the maximum population, while the north east and north west has the least population.

3. Insights from the relationship amongst features with respect to region
- south east has the highest age as compared to other regions.
- north west possess the highest bmi as compared to other regions.
- South East has the highest number of children as compared to other region.
- South West displays the highest insurance charges.

4. Insights from the relationship amongst features with respect to gender.
- The male gender has slightly higher age as compared to the female gender.
- The female and male gender has an overlapping BMI, and number of children.
- The female gender has the highest charges.

5. Insights from the relationship amongst features with respect to smokers.
- Majority of the population are not smokers especially those above the age of 30years old while those less than 30 years old are smokers.
- Those with BMI less than 20 are smokers whereas others with higher BMI are not smokers. 
- The population samples that are with a single child or no child at all are smokers while the non-smokers have more than 1 child.
### Technologies Used
    1) Python
    2) Pandas, NumPy
    3) Scikit-learn
    4) Matplotlib
    5) seaborn
### License
    MIT License
