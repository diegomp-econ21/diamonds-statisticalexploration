# diamonds-statisticalexploration
Exploring descriptive and inferential statistics of classic "diamonds" dataset. Regression analysis and machine learning techniques. Made for the Statistical Analysis Using R course taught by INFOPUCP. Lots of thanks to Michael for his help in building this script. 

This repository contains a complete descriptive and inferential statistical analysis using the classic `diamonds` dataset in R. The project covers everything from simulation and imputation of missing data to predictive modeling and statistical hypothesis testing.
The R script (`script.R`) is structured in the following methodological phases:

1. **Data Imputation with KNN:** Artificial simulation of 5% missing values in key variables (`price`, `x`, `y`, `z`) and robust imputation using nearest neighbors method (KNN).

2. **Descriptive Statistics and Moments:** Analysis of skewness, kurtosis, and calculation of optimal intervals using the Freedman-Diaconis rule.

3. **Normality Tests:** Graphical evaluation (QQ-plots, kernel density) and formal evaluation using the Shapiro-Wilk test.

4. **Distribution Fitting:** Parametric comparison between Normal, Log-Normal, and Gamma distributions (using the `fitdistrplus` package).

5. **Multiple Linear Regression:** Modeling of price based on its physical dimensions and critical diagnosis of assumptions (heteroscedasticity and non-normality of residuals).

6. **Logistic Regression (Classification):** Binary prediction of "expensive" vs. "cheap" diamonds with evaluation using a confusion matrix and ROC curve (AUC).

7. **Analysis of Variance (ANOVA):** Hypothesis testing and post-hoc inference using Tukey's method to evaluate the impact of cut quality on price.
