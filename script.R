#Authors: Diego & Michael

library(ggplot2)
library(dplyr)
library(moments)
library(fitdistrplus)
library(VIM)      # For KNN imputation
library(broom)    # For model metrics
library(pROC)     # For ROC curve
library(multcomp)

# =========================================================
# 0. DATA IMPUTATION WITH KNN
# =========================================================
# IMPORTANT: The original dataset does not contain missing values.
# For methodological purposes and to demonstrate the technique, NA values
# are artificially generated and subsequently imputed using the KNN algorithm.
# This is a good professional practice because real-world data
# almost always comes with missing values.

# 1. Reduce the dataset to optimize RAM usage
# We use a sample of 5,000 rows to make neighbor calculations smooth
set.seed(123)
df_small <- diamonds %>% sample_n(5000)

# 2. Define variables and create missing values (NA)
vars_na <- c("price", "x", "y", "z")
df_na <- df_small

# Randomly remove 5% of the data in each selected variable
for (v in vars_na) {
  idx <- sample(1:nrow(df_na), size = 0.05 * nrow(df_na))
  df_na[idx, v] <- NA
}

# 3. Check for missing values before imputation
cat("Missing values in the sample (before imputation):\n")
print(colSums(is.na(df_na)))

# 4. KNN Imputation
# Note: When working with 5,000 rows, the computational load is manageable for standard devices.
df_imp <- kNN(df_na,
              variable = vars_na,
              k = 5,
              imp_var = FALSE)

# 5. Final Verification
cat("\nMissing values after imputation (5k Sample):\n")
print(colSums(is.na(df_imp)))

# =========================================================
# 1. VARIABLE OF INTEREST SELECTION
# =========================================================
# We select the "price" variable as our primary target/variable of interest
df <- df_imp
x <- df_imp$price

# =========================================================
# 2. INITIAL EXPLORATORY DATA ANALYSIS
# =========================================================
cat("\n========== BASIC DESCRIPTIVE STATISTICS ==========\n")
summary(x)

# Basic Histogram
hist(x, main = "Histograma del precio", xlab = "Precio", col = "lightblue")

# Approximate Mode (using rounded prices)
moda <- names(which.max(table(round(x))))
cat("\nApproximate Mode (most frequent price):", moda, "\n")

# INTERPRETATION:
# Price exhibits high dispersion and a clear positive (right-tailed) skewness,
# with prominent extreme values on the right. Most diamonds are concentrated
# within the lower price range, stretching into a long tail toward high prices.

# =========================================================
# 3. SKEWNESS AND KURTOSIS
# =========================================================
skew_val <- skewness(x)
kurt_val <- kurtosis(x)

cat("Skewness Coeff: ", skew_val, "\n")
cat("Kurtosis:       ", kurt_val, "\n")

# INTERPRETATION:
# - The skewness coefficient is positive (>0), indicating a long right tail.
#   This implies more observations are clustered to the left (low prices)
#   while a few extremely high values pull the mean to the right.
# - Kurtosis is greater than 3 (the reference value for a normal distribution),
#   classifying it as a leptokurtic distribution. This means it features heavier
#   tails and a sharper peak than a normal distribution.

# =========================================================
# 4. FORMAL NORMALITY TEST (Shapiro–Wilk)
# =========================================================
cat("\n========== NORMALITY TEST ==========\n")

set.seed(123)
muestra <- sample(x, 5000)

shapiro_test <- shapiro.test(muestra)
cat("Shapiro-Wilk test p-value:", shapiro_test$p.value, "\n")

# INTERPRETATION:
# p-value < 0.05 -> Reject the null hypothesis ($H_0$) of normality.
# Conclusion: Diamond prices DO NOT follow a normal distribution.
# This formally confirms the patterns observed in the histogram and distribution moments.

# =========================================================
# 5. BINNING RULE FOR INTERVALS
# =========================================================
cat("\n========== INTERVAL CONSTRUCTION ==========\n")
# Given the positive skewness and presence of outliers,
# the Freedman–Diaconis rule is applied to determine optimal bin width.

k <- nclass.FD(x)
cat("Optimal number of intervals (Freedman-Diaconis):", k, "\n")

# =========================================================
# 6. CLASS INTERVAL CONSTRUCTION
# =========================================================
rango <- range(x)
A <- diff(rango) / k  # Interval width (amplitude)

m <- min(x)
L <- m + A * (0:k)    # Class limits
L[length(L)] <- max(x) # Adjust the last boundary to strictly include the maximum value

cat("Width of each interval:", round(A, 2), "\n")
cat("Class limits:\n")
print(round(L, 2))

# Class marks (midpoint of each interval)
marcas <- (L[1:k] + L[2:(k + 1)]) / 2
cat("\nClass marks:\n")
print(round(marcas, 2))

# =========================================================
# 7. BINNING AND FREQUENCY TABLE
# =========================================================
grupo <- cut(x, breaks = L, include.lowest = TRUE)

Frec_abs <- table(grupo)
Frec_rel <- prop.table(Frec_abs)
Frec_acum <- cumsum(Frec_abs)

frecuencias <- data.frame(
  Interval = names(Frec_abs),
  Absolute_Frequency = as.numeric(Frec_abs),
  Relative_Frequency = as.numeric(Frec_rel),
  Cumulative_Frequency = as.numeric(Frec_acum)
)

cat("\n========== FREQUENCY TABLE ==========\n")
print(frecuencias)

# =========================================================
# 8. HISTOGRAM WITH OPTIMAL BINS
# =========================================================
hist(x, breaks = L, col = "lightblue",
     main = "Price Histogram with Optimal Intervals",
     xlab = "Price (USD)")

# =========================================================
# 9. GRAPHICAL NORMALITY ANALYSIS
# =========================================================
cat("\n========== GRAPHICAL NORMALITY ANALYSIS ==========\n")

# Estimated Density (Kernel)
plot(density(x), main = "Densidad estimada del precio",
     xlab = "Precio", col = "blue", lwd = 2)

# Histogram with overlaid density curve (ggplot2)
ggplot(df, aes(x = price)) +
  geom_histogram(aes(y = after_stat(density)), breaks = L,
                 fill = "grey", color = "black", alpha = 0.7) +
  geom_density(color = "blue", size = 1.2) +
  labs(title = "Distribución del precio con curva de densidad",
       x = "Precio (USD)", y = "Densidad") +
  theme_minimal()

# QQ-plot (Quantile-Quantile plot)
qqnorm(x, main = "QQ-plot para precio")
qqline(x, col = "red", lwd = 2)

# INTERPRETATION OF THE QQ-PLOT:
# A stark deviation from normality is evident. The sample points deviate
# significantly from the reference line, particularly at the tails.
# - In the lower tail (low prices), points fall below the line.
# - In the upper tail (high prices), points soar above the line.
# This pattern strongly confirms the positive skewness identified earlier.

# =========================================================
# 10. CUMULATIVE RELATIVE HISTOGRAM FUNCTION
# =========================================================
# This custom function displays the cumulative probability up to each interval boundary
hist_rel_acum <- function(x, L) {
  h <- hist(x, breaks = L, right = FALSE, plot = FALSE)
  h$density <- cumsum(h$counts) / length(x)
  
  plot(h, freq = FALSE, xaxt = "n", col = "lightgray",
       main = "Relative Cumulative Frequencies",
       xlab = "Price Intervals", ylab = "Cumulative Probability")
  
  axis(1, at = L, las = 2, cex.axis = 0.8)  
  
  # Add data labels for cumulative probability values
  text(h$mids, h$density / 2,
       labels = round(h$density, 3), col = "blue", cex = 0.8)
  
  # Smoothed cumulative density curve
  dens_x <- density(x)
  dens_x$y <- cumsum(dens_x$y) * (dens_x$x[2] - dens_x$x[1])
  
  lines(dens_x, col = "blue", lwd = 2)
  
  # INTERPRETATION:
  # This visualization highlights the percentage of diamonds that fall
  # below specific price thresholds.. 
}

# Execute function
hist_rel_acum(x, L)

# =========================================================
# 11. PARAMETRIC DISTRIBUTION FITTING
# =========================================================
cat("\n========== DISTRIBUTION FITTING ==========\n")

# Normal Distribution Fit
fit_normal <- fitdist(x, "norm")
cat("\n--- Normal Distribution ---\n")
print(summary(fit_normal))

# Log-Normal Distribution Fit (tailored for positively skewed data)
fit_lognormal <- fitdist(x, "lnorm")
cat("\n--- Log-Normal Distribution ---\n")
print(summary(fit_lognormal))

# Gamma Distribution Fit (requires scaling due to large numeric magnitudes)
x_scaled <- x / 1000  # Scale down to thousands for numerical stability
fit_gamma <- fitdist(x_scaled, "gamma")
cat("\n--- Gamma Distribution (data scaled / 1000) ---\n")
print(summary(fit_gamma))

# INTERPRETATION OF DISTRIBUTION FITTING:
# The normal distribution is conceptually flawed here because prices cannot drop below zero
# and they feature a long right tail. Log-normal and Gamma distributions are
# mathematically better suited for datasets with these specific constraints.

# =========================================================
# 12. GRAPHICAL COMPARISON OF FITS
# =========================================================
# Comparing Normal vs Log-normal models
plot.legend <- c("Normal", "Lognormal")

# Density Comparison
denscomp(list(fit_normal, fit_lognormal), 
         legendtext = plot.legend,
         main = "Empirical vs. Theoretical Densities Comparison")

# QQ-plot Comparison
qqcomp(list(fit_normal, fit_lognormal), 
       legendtext = plot.legend,
       main = "Comparative QQ-Plots")

# CDF Comparison (Cumulative Distribution Function)
cdfcomp(list(fit_normal, fit_lognormal), 
        legendtext = plot.legend,
        main = "Empirical vs. Theoretical CDFs Comparison")

# INTERPRETATION:
# The log-normal model should provide a far better fit, especially
# across the distribution tails where the standard normal curve fails completely.

# =========================================================
# 13. LOGARITHMIC TRANSFORMATION
# =========================================================
cat("\n========== LOGARITHMIC TRANSFORMATION ==========\n")
# Log-transformation is a common standard to correct severe positive skewness

df <- df %>% mutate(log_price = log(price))

# Histogram of transformed log-data
ggplot(df, aes(x = log_price)) +
  geom_histogram(aes(y = after_stat(density)), bins = 50,
                 fill = "lightblue", color = "black", alpha = 0.7) +
  geom_density(color = "darkblue", size = 1.2) +
  labs(title = "Distribution of Log-Transformed Price",
       x = "Log(Price)", y = "Density") +
  theme_minimal()

# QQ-plot of transformed log-data
qqnorm(df$log_price, main = "Normal QQ-Plot for Log-Price")
qqline(df$log_price, col = "blue", lwd = 2)

# Normality test on log-transformed data
muestra_log <- sample(df$log_price, 5000)
shapiro_log <- shapiro.test(muestra_log)
cat("Shapiro-Wilk test for log-price p-value:", shapiro_log$p.value, "\n")

# INTERPRETATION OF THE TRANSFORMATION:
# The log-transformation significantly reduces skewness, pulling the data closer
# to a bell shape. However, the Shapiro-Wilk test will likely still reject normality
# (p-value < 0.05). This indicates that despite major improvement, it is not perfectly
# normal. A very common trait in organic, real-world data.

# =========================================================
# 14. MULTIPLE LINEAR REGRESSION
# =========================================================
cat("\n========== LINEAR REGRESSION ==========\n")

# Subsetting predictors for the model
df_reg <- df[, c("price", "x", "y", "z")]

# Linear Regression Model: Price explained by spatial dimensions x, y, and z
reg_lineal <- lm(price ~ x + y + z, data = df_reg)
summary(reg_lineal)

cat("\nModel Formula Interpretation:\n")
cat("price =", round(coef(reg_lineal)[1], 2), 
    "+", round(coef(reg_lineal)[2], 2), "* x",
    "+", round(coef(reg_lineal)[3], 2), "* y",
    "+", round(coef(reg_lineal)[4], 2), "* z\n")

# =========================================================
# 15. LINEAR REGRESSION ASSUMPTIONS DIAGNOSTIC
# =========================================================
cat("\n========== MODEL DIAGNOSTICS ==========\n")
# Set up a 2x2 grid layout for standard regression diagnostics
#x11()
par(mfrow = c(2, 2))  
plot(reg_lineal)
par(mfrow = c(1, 1))  # Restore default layout

# INTERPRETATION OF DIAGNOSTIC PLOTS:
#
# 1. Residuals vs Fitted
#    A non-random pattern is highly visible (curved red trend line),
#    implying that the true underlying relationship is non-linear.
#    Furthermore, residual dispersion expands as fitted values increase,
#    revealing heteroscedasticity. This violates the constant variance assumption.
#
# 2. Normal Q-Q Plot (Residuals Normality)
#    Residual points systematically drift away from the baseline at both ends.
#    This shows that the errors are NOT normally distributed and feature heavy tails 
#    and prominent outliers, violating the normality assumption.
#
# 3. Scale-Location
#    An upward trend line confirms heterocedasticity.
#    Error variance increases proportionally with diamond price tags.
#
# 4. Residuals vs Leverage
#    A few distinct data points show high leverage and high Cook's distance values.
#    These points have an outsized impact on the coefficient estimations
#    and warrant individual inspection.

# =========================================================
# 16. MODEL QUALITY METRICS
# =========================================================
cat("\n========== MODEL METRICS ==========\n")
metricas <- glance(reg_lineal) %>%
  dplyr::select(adj.r.squared, sigma, AIC, BIC, p.value)

print(metricas)

# Interpretation of Metrics:
# - adj.r.squared: Variance explained adjusted for the total number of predictors.
# - sigma: Residual Standard Error (estimate of the standard deviation of the error term).
# - AIC/BIC: Information criteria metrics used for model comparison (lower values indicate better fit).
# - p.value: Global significance of the regression model.

# =========================================================
# 17. GRAPHICAL RELATIONSHIP ANALYSIS
# =========================================================
# Mapping Dimension X against Price
ggplot(df_reg, aes(x = x, y = price)) +
  geom_point(alpha = 0.3, color = "steelblue") +
  geom_smooth(method = "lm", color = "red", se = TRUE) +
  labs(title = "Relationship between Dimension X and Price",
       x = "Dimension X (mm)", y = "Price (USD)") +
  theme_minimal()

# INTERPRETATION:
# A strong positive correlation is observed between x (diamond length) and price.
# However, variance is unstable and expands as x grows, reinforcing our evidence 
# of heteroscedasticity. The underlying shape looks slightly curved, suggesting
# a simple linear path is insufficient. 

# =========================================================
# 18. LOGISTIC REGRESSION
# =========================================================
cat("\n========== LOGISTIC REGRESSION ==========\n")
# Continuous pricing is split into a binary category using the median value
# as the strict cutoff threshold.
# 1 = "expensive" (price >= median), 0 = "affordable" (price < median).
# Splitting by median ensures a balanced target variable (~50% split),
# creating optimal baseline training conditions for the logistic classifier.

mediana <- median(df$price)
cat("Median Price:", mediana, "USD\n")

df$price_bin <- ifelse(df$price >= mediana, 1, 0)
df$price_bin <- as.factor(df$price_bin)

# Frequency distribution of the binarized target variable
print(table(df$price_bin))

# Logistic Model: Predicting the probability of being "expensive" based on dimensions
log_model <- glm(price_bin ~ x + y + z, 
                 data = df, 
                 family = "binomial")

summary(log_model)

# LOGISTIC REGRESSION INTERPRETATION:
# Positive coefficients show that expanding dimensions directly increase the probability
# of the diamond being classified as "expensive".
# 
# WARNING NOTE: "fitted probabilities numerically 0 or 1 occurred"
# This warning reflects (near) perfect separation. The predictor variables (x, y, z) 
# split the two binary states so effectively that the algorithm approaches convergence limits.
# In data science context, this indicates high predictive value: dimensions are 
# excellent indicators of relative price tiers.

# =========================================================
# 19. PREDICTION AND CLASSIFICATION EVALUATION
# =========================================================
cat("\n========== LOGISTIC MODEL EVALUATION ==========\n")

# Extracting predicted probabilities
prob <- predict(log_model, type = "response")

# Classifying using a standard 0.5 threshold (since target classes are balanced)
pred_class <- ifelse(prob >= 0.5, 1, 0)

# Extract observed target states
observed <- as.numeric(as.character(df$price_bin))

# Global Accuracy Computation
accuracy <- mean(pred_class == observed)
cat("Model Accuracy:", round(accuracy * 100, 2), "%\n")

# Confusion Matrix Generation
cat("\nConfusion Matrix:\n")
confusion_matrix <- table(Observed = observed, Predicted = pred_class)
print(confusion_matrix)

# CONFUSION MATRIX INTERPRETATION:
# - True Negatives (Top-Left): "Affordable" correctly classified.
# - False Positives (Top-Right): "Affordable" incorrectly labeled as expensive.
# - False Negatives (Bottom-Left): "Expensive" missed as affordable.
# - True Positives (Bottom-Right): "Expensive" correctly classified.

# Computing Evaluation Classification Metrics
if (all(dim(confusion_matrix) == c(2,2))) {
  TN <- confusion_matrix[1,1]
  FP <- confusion_matrix[1,2]
  FN <- confusion_matrix[2,1]
  TP <- confusion_matrix[2,2]
  
  sensibilidad <- TP / (TP + FN)  # True Positive Rate / Recall
  especificidad <- TN / (TN + FP)  # True Negative Rate / Specificity
  precision <- TP / (TP + FP)      # Positive Predictive Value / Precision
  
  cat("\nSensitivity (Recall):", round(sensibilidad * 100, 2), "%\n")
  cat("Specificity:         ", round(especificidad * 100, 2), "%\n")
  cat("Precision:           ", round(precision * 100, 2), "%\n")
}

# 20. ROC CURVA ANALYSIS (Receiver Operating Characteristic)
# =========================================================
cat("\n========== ROC CURVE ==========\n")
# The ROC curve tracks how effectively the model separates the binary classes
# across every possible probability threshold.

roc_obj <- roc(df$price_bin, prob, levels = c("0", "1"))

# AUC Metric Extraction (Area Under the Curve)
auc_valor <- auc(roc_obj)
cat("Area Under the ROC Curve (AUC):", round(auc_valor, 4), "\n")

# STANDARD AUC BENCHMARKS:
# - AUC = 0.5: Random Guessing (Zero predictive capacity)
# - AUC = 0.7-0.8: Acceptable Performance
# - AUC = 0.8-0.9: Excellent Performance
# - AUC = 0.9-1.0: Outstanding Classifier Performance
# An AUC value highly approaching 1.00 (our current output) confirms that spatial 
# variables x, y, and z function as highly robust predictors for classification.

# Drawing the ROC Graph
plot(roc_obj, col = "blue", lwd = 2, 
     main = "ROC Curve - Logistic Model")
abline(a = 0, b = 1, lty = 2, col = "gray")  # Reference line representing random choice (AUC = 0.5)

# Append AUC values to the plot legend space
legend("bottomright", 
       legend = paste("AUC =", round(auc_valor, 4)),
       col = "blue", lwd = 2, bty = "n")

# INTERPRETATION OF THE ROC GRAPH:
# The blue model performance curve shoots up vertically toward the top-left margin 
# before plateauing. This shows the classifier captures a high true positive rate 
# while keeping false positives near zero. The further the blue line stays from the 
# grey diagonal line, the higher the model's classification accuracy.

# =========================================================
# INFERENTIAL STATISTICS - ANOVA
# =========================================================

summary(df_imp$price)

# Convert cut to a structural categorical factor
df_imp$cut <- factor(df_imp$cut)

# Summary table: tracking descriptive metrics across cuts
tabla1 = df_imp %>%
  group_by(cut) %>%
  summarise(Mean = mean(price, na.rm = TRUE),
            Median = median(price, na.rm = TRUE))

print(tabla1)

# Visualization of Pricing Breakdown Across Cut Categories
ggplot(df_imp, aes(x = cut, y = price, fill = cut)) +
  geom_boxplot() +
  labs(title = "Price Distribution by Diamond Cut Quality", 
       x = "Cut Quality", 
       y = "Price (USD)") +
  theme_minimal() +
  scale_fill_brewer(palette = "Set3")

# Formulating Analysis of Variance Model (ANOVA)
# H0: Population means are completely equal across groups
# H1: At least one group mean is significantly different

modelo <- aov(price ~ cut, data = df_imp)
summary(modelo)

# Execute Post-Hoc Multiple Pairwise Comparisons (Tukey HSD)
tukey_result <- TukeyHSD(modelo)

# Alternative formulation using simultaneous linear inferences
comparaciones <- glht(modelo, linfct = mcp(cut = "Tukey"))
summary(comparaciones)

# Plotting Tukey Confidence Intervals with wider layout parameters for long labels
par(mar = c(5, 8, 4, 2))
plot(tukey_result, las = 1)
par(mar = c(5, 4, 4, 2)) # Reset default plot boundaries

# =========================================================
# 21. GENERAL CONCLUSION SUMMARY
# =========================================================
cat("\n========== GENERAL CONCLUSIONS ==========\n")
cat("1. Diamond market prices strictly DO NOT follow a standard normal distribution.\n")
cat("2. The target variable exhibits strong positive skewness and high leptokurtic peaks.\n")
cat("3. Logarithmic scaling reduces skewness but does not achieve perfect normal symmetry.\n")
cat("4. The Log-Normal parametric model provides the best theoretical data distribution fit.\n")
cat("5. Linear modeling violates key assumptions due to prominent heteroscedasticity.\n")
cat("6. Logistic models using dimensions (x,y,z) predict price tiers with high accuracy (AUC ~ 1.00).\n")
cat("7. KNN imputation effectively handles missing values while maintaining multivariate data structures.\n")

