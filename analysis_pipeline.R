# ============================================================
# Publication-Ready Weighted Mixed-Effects Logistic Models
# Within-Between Decomposition for Passive-Sensing Features
# ============================================================
#
# ANALYSIS PIPELINE OVERVIEW:
# ----------------------------
# This script implements a complete analysis pipeline for examining
# associations between passive-sensing features and health-related
# quality of life (HRQoL) outcomes using weighted mixed-effects
# logistic regression with within-between person decomposition.
#
# STATISTICAL APPROACH:
# ---------------------
# 1. Data Preprocessing:
#    - Exclude outlier participant (jmatdC5x)
#    - Recode gender variable (2 -> 1)
#    - Remove rhythm timing columns (less interpretable)
#    - Apply MICE imputation for missing data (sklearn-like approach)
#
# 2. Coverage-Based Weighting:
#    - Calculate window coverage from missingness patterns
#    - Apply gamma-based sensitivity analysis (0, 0.5, 1, 2)
#    - Normalize weights within participants
#
# 3. Feature Screening:
#    - Univariate GLMM screening with FDR correction (BH method)
#    - Within-between decomposition for each feature
#    - Volcano plots for visualization
#
# 4. Final Multivariable Models:
#    - Profile likelihood confidence intervals (not Wald)
#    - Odds ratios with 95% CIs
#    - Forest plots for interpretation
#
# KEY STATISTICAL CHOICES:
# ------------------------
# - Confidence Intervals: Profile likelihood (method = "profile")
#   Rationale: More accurate than Wald CIs for GLMMs with binary
#   outcomes and random effects. Wald CIs assume normality of
#   sampling distribution, which is often violated in mixed models.
#
# - FDR Correction: Benjamini-Hochberg method
#   Rationale: Controls false discovery rate while maintaining
#   statistical power for multiple comparisons.
#
# - MICE Imputation: Predictive mean matching (pmm)
#   Rationale: Robust for highly correlated passive-sensing features.
#   Mirrors sklearn IterativeImputer approach from original pipeline.
#
# OUTPUTS:
# --------
# For each gamma value (0, 0.5, 1, 2):
#   - Preprocessed datasets at each stage
#   - Univariate screening results with FDR-corrected p-values
#   - Final multivariable model with profile likelihood CIs
#   - Publication-quality figures (PNG, TIFF, PDF, SVG at 600 DPI)
#   - Diagnostic information and model summaries
#
# REPRODUCIBILITY:
# ----------------
# - All random seeds are set (MICE_SEED = 123)
# - Session information is saved for each gamma
# - Complete model objects are saved as RDS files
# - All intermediate datasets are written to CSV
#
# USAGE:
# ------
# 1. Ensure features_extracted.csv exists in the input directory
# 2. Adjust configuration parameters below if needed
# 3. Run the full script: source("analysis_pipeline_called.R")
# 4. Results will be saved in glmer_weighted_outputs/gamma_*/
#
# AUTHORS: Analysis pipeline for passive-sensing HRQoL study
# DATE: 2026
# ============================================================

# -----------------------------
# 0) Configuration
# -----------------------------

PROJECT_DIR <- file.path(path.expand("~"), "Documents", "Projects", "Lalaby")
INPUT_FILE <- file.path(PROJECT_DIR, "features_extracted.csv")
BASE_OUTPUT_DIR <- file.path(PROJECT_DIR, "glmer_weighted_outputs")

cat("============================================================\n")
cat("Publication-Ready Analysis Pipeline\n")
cat("============================================================\n\n")

cat("Project directory:", PROJECT_DIR, "\n")
cat("Input file:", INPUT_FILE, "\n")
cat("Output directory:", BASE_OUTPUT_DIR, "\n\n")

# Column identifiers
USER_COL <- "user"
Y_COL <- "response"
MISS_COL <- "w_missings"
WEIGHT_COL <- "w_miss"

# Window and coverage parameters
WINDOW_LENGTH <- 288
MIN_COVERAGE <- 0.65
MIN_WINDOWS_PER_USER <- 5

# Sensitivity analysis gamma values
GAMMA_VALUES <- c(0, 0.5, 1, 2)

# Quality and filtering parameters
MIN_QUALITY <- 1e-6

# Covariates for final models
FIXED_COVARIATES_CONT <- c("age", "imc")
FIXED_COVARIATES_CAT <- c("gender", "is_weekend")

# Feature selection parameters
TOP_N_FINAL <- 5
FDR_ALPHA <- 0.10
CLIP_Z <- 8
MIN_OBS_PER_USER_MODEL <- 2

# GLMM optimization settings
NAGQ_SCREENING <- 0
NAGQ_FINAL <- 1
MAXFUN <- 2e5

# Optional: limit features for testing (set to Inf for full analysis)
MAX_FEATURES_FOR_TESTING <- Inf

# Feature selection strategy
USE_FIXED_FINAL_FEATURES <- TRUE

FINAL_FEATURES_FIXED <- c(
  "mean_night_avg_temperature",
  "mean_usage_light",
  "mean_day_receivedmb",
  "max_distance_from_home"
)

# -----------------------------
# 0.1) MICE Imputation Settings
# -----------------------------
# MICE (Multiple Imputation by Chained Equations) is applied before
# coverage filtering to mirror the original Python IterativeImputer approach.
#
# Key parameters:
# - MICE_M = 1: Single imputation (like sklearn IterativeImputer)
#   For formal multiple imputation, increase to 5-10 and pool estimates
# - MICE_NUMERIC_METHOD = "pmm": Predictive mean matching
#   More robust than normal prediction for correlated features
# - MICE_MAX_PREDICTORS = 15: Limits predictors per target
#   Prevents singular systems in highly correlated data

USE_MICE_IMPUTATION <- TRUE
MICE_M <- 1
MICE_MAXIT <- 10
MICE_SEED <- 123
MICE_NUMERIC_METHOD <- "pmm"
MICE_PRINT_FLAG <- FALSE

MICE_MAX_PREDICTORS <- 15
MICE_QUICKPRED_MINCOR <- 0.02
MICE_QUICKPRED_MINPUC <- 0.25
MICE_RIDGE <- 1e-05

MICE_STOP_ON_ERROR <- TRUE

# -----------------------------
# 0.2) Figure Settings
# -----------------------------
# Publication-quality figure parameters
# All figures exported at 600 DPI in multiple formats

FIG_LABEL_WIDTH <- 24
FIG_BASE_SIZE <- 16
FIG_LABEL_SIZE <- 3.6

MAP_LABEL_WIDTH <- 18
MAP_BASE_SIZE <- 22
MAP_LABEL_SIZE <- 5.2
MAP_TOP_LABELS <- 12
MAP_POINT_SIZE <- 5.4

# -----------------------------
# 1) Package Setup
# -----------------------------

required_packages <- c("lme4", "ggplot2", "ggrepel", "dplyr", "scales", "mice")

missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]

if (length(missing_packages) > 0) {
  stop(
    "Missing required packages. Install them with:\ninstall.packages(c(",
    paste(sprintf('"%s"', missing_packages), collapse = ", "),
    "))",
    call. = FALSE
  )
}

library(lme4)
library(ggplot2)
library(ggrepel)
library(dplyr)
library(mice)

dir.create(BASE_OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

cat("All required packages loaded successfully.\n\n")

# -----------------------------
# 2) Utility Functions
# -----------------------------

weighted_mean <- function(x, w, eps = 1e-12) {
  x <- as.numeric(x)
  w <- as.numeric(w)
  ok <- is.finite(x) & is.finite(w) & w > 0
  if (!any(ok)) return(NA_real_)
  sum(w[ok] * x[ok]) / (sum(w[ok]) + eps)
}

weighted_sd <- function(x, w, eps = 1e-12) {
  x <- as.numeric(x)
  w <- as.numeric(w)
  ok <- is.finite(x) & is.finite(w) & w > 0
  if (!any(ok)) return(NA_real_)
  mu <- weighted_mean(x[ok], w[ok], eps = eps)
  sqrt(max(sum(w[ok] * (x[ok] - mu)^2) / (sum(w[ok]) + eps), 0))
}

weighted_z <- function(x, w, tol = 1e-8, clip = CLIP_Z) {
  x <- as.numeric(x)
  mu <- weighted_mean(x, w)
  sd <- weighted_sd(x, w)
  
  if (!is.finite(mu) || !is.finite(sd) || sd < tol) {
    return(rep(0, length(x)))
  }
  
  z <- (x - mu) / sd
  
  if (!is.null(clip) && is.finite(clip)) {
    z <- pmax(pmin(z, clip), -clip)
  }
  
  z
}

safe_name <- function(x) {
  x <- gsub("[^A-Za-z0-9_]+", "_", as.character(x))
  x <- gsub("_+", "_", x)
  x <- gsub("^_|_$", "", x)
  x[x == ""] <- "x"
  x <- ifelse(grepl("^[0-9]", x), paste0("x_", x), x)
  make.names(x, unique = TRUE)
}

median_impute_numeric <- function(dat, exclude_cols = character()) {
  for (nm in names(dat)) {
    if (nm %in% exclude_cols) next
    
    if (is.numeric(dat[[nm]])) {
      med <- suppressWarnings(median(dat[[nm]], na.rm = TRUE))
      if (is.finite(med)) {
        dat[[nm]][is.na(dat[[nm]])] <- med
      }
    }
  }
  
  dat
}

missingness_summary <- function(dat, cols = names(dat)) {
  cols <- intersect(cols, names(dat))
  
  data.frame(
    variable = cols,
    n_missing = vapply(cols, function(nm) sum(is.na(dat[[nm]])), integer(1)),
    prop_missing = vapply(cols, function(nm) mean(is.na(dat[[nm]])), numeric(1)),
    class = vapply(cols, function(nm) paste(class(dat[[nm]]), collapse = "/"), character(1)),
    stringsAsFactors = FALSE
  ) %>%
    arrange(desc(prop_missing), desc(n_missing), variable)
}

# -----------------------------
# 3) MICE Imputation Functions
# -----------------------------

cap_predictor_matrix <- function(work, pred, max_predictors = MICE_MAX_PREDICTORS) {
  if (!is.finite(max_predictors) || max_predictors <= 0) {
    return(pred)
  }
  
  for (target in rownames(pred)) {
    predictors <- colnames(pred)[pred[target, ] != 0]
    
    if (length(predictors) <= max_predictors) {
      next
    }
    
    cors <- vapply(
      predictors,
      function(predictor) {
        suppressWarnings(
          cor(
            as.numeric(work[[target]]),
            as.numeric(work[[predictor]]),
            use = "pairwise.complete.obs"
          )
        )
      },
      numeric(1)
    )
    
    cors[!is.finite(cors)] <- 0
    
    keep <- predictors[
      order(abs(cors), decreasing = TRUE)
    ][seq_len(min(max_predictors, length(predictors)))]
    
    drop <- setdiff(predictors, keep)
    
    pred[target, drop] <- 0
  }
  
  pred
}

median_fallback_for_columns <- function(dat, cols) {
  cols <- intersect(cols, names(dat))
  
  for (nm in cols) {
    if (!is.numeric(dat[[nm]])) {
      next
    }
    
    med <- suppressWarnings(median(dat[[nm]], na.rm = TRUE))
    
    if (is.finite(med)) {
      dat[[nm]][is.na(dat[[nm]])] <- med
    }
  }
  
  dat
}

apply_mice_imputation <- function(dat, gamma, output_dir) {
  if (!USE_MICE_IMPUTATION) {
    return(dat)
  }
  
  cat("Applying MICE imputation before coverage filtering/weighting...\n")
  
  write.csv(
    dat,
    file.path(output_dir, "analysis_dataset_after_preprocessing_pre_mice.csv"),
    row.names = FALSE
  )
  
  numeric_cols <- names(dat)[vapply(dat, is.numeric, logical(1))]
  cols_with_missing <- numeric_cols[
    vapply(dat[numeric_cols], function(x) any(is.na(x)), logical(1))
  ]
  
  write.csv(
    missingness_summary(dat, numeric_cols),
    file.path(output_dir, paste0("mice_missingness_before_gamma_", gsub("\\.", "p", gamma), ".csv")),
    row.names = FALSE
  )
  
  if (length(cols_with_missing) == 0) {
    cat("  No numeric columns with missing values. MICE skipped.\n\n")
    return(dat)
  }
  
  eligible_cols <- cols_with_missing[
    vapply(
      cols_with_missing,
      function(nm) {
        x <- dat[[nm]]
        obs <- x[!is.na(x)]
        length(obs) >= 3 && length(unique(obs)) >= 2
      },
      logical(1)
    )
  ]
  
  ineligible_cols <- setdiff(cols_with_missing, eligible_cols)
  
  if (length(ineligible_cols) > 0) {
    cat("  Columns with missingness but not eligible for MICE; using median fallback:\n")
    print(ineligible_cols)
    dat <- median_fallback_for_columns(dat, ineligible_cols)
  }
  
  if (length(eligible_cols) == 0) {
    cat("  No eligible columns for MICE. Returning median-completed data.\n\n")
    return(dat)
  }
  
  if (length(eligible_cols) == 1) {
    cat("  Only one eligible column for MICE; using median fallback.\n\n")
    dat <- median_fallback_for_columns(dat, eligible_cols)
    
    write.csv(
      missingness_summary(dat, numeric_cols),
      file.path(output_dir, paste0("mice_missingness_after_gamma_", gsub("\\.", "p", gamma), ".csv")),
      row.names = FALSE
    )
    
    return(dat)
  }
  
  work <- dat[, eligible_cols, drop = FALSE]
  
  pred <- mice::quickpred(
    work,
    mincor = MICE_QUICKPRED_MINCOR,
    minpuc = MICE_QUICKPRED_MINPUC
  )
  
  diag(pred) <- 0
  
  pred <- cap_predictor_matrix(
    work = work,
    pred = pred,
    max_predictors = MICE_MAX_PREDICTORS
  )
  
  method <- rep(MICE_NUMERIC_METHOD, length(eligible_cols))
  names(method) <- eligible_cols
  
  zero_pred_targets <- rownames(pred)[rowSums(pred != 0) == 0]
  
  if (length(zero_pred_targets) > 0) {
    method[zero_pred_targets] <- "mean"
  }
  
  write.csv(
    data.frame(
      variable = names(method),
      method = unname(method),
      n_predictors = rowSums(pred != 0),
      stringsAsFactors = FALSE
    ),
    file.path(output_dir, paste0("mice_methods_gamma_", gsub("\\.", "p", gamma), ".csv")),
    row.names = FALSE
  )
  
  write.csv(
    pred,
    file.path(output_dir, paste0("mice_predictor_matrix_gamma_", gsub("\\.", "p", gamma), ".csv"))
  )
  
  mice_obj <- tryCatch(
    mice::mice(
      work,
      m = MICE_M,
      maxit = MICE_MAXIT,
      method = method,
      predictorMatrix = pred,
      seed = MICE_SEED,
      printFlag = MICE_PRINT_FLAG,
      ridge = MICE_RIDGE
    ),
    error = function(e) e
  )
  
  if (inherits(mice_obj, "error")) {
    msg <- paste0("MICE imputation failed: ", conditionMessage(mice_obj))
    
    if (MICE_STOP_ON_ERROR) {
      stop(msg, call. = FALSE)
    }
    
    warning(msg)
    dat <- median_fallback_for_columns(dat, eligible_cols)
  } else {
    completed <- mice::complete(mice_obj, action = 1)
    
    dat[, eligible_cols] <- completed[, eligible_cols, drop = FALSE]
    
    saveRDS(
      mice_obj,
      file.path(output_dir, paste0("mice_object_gamma_", gsub("\\.", "p", gamma), ".rds"))
    )
    
    write.csv(
      data.frame(
        completed_column = eligible_cols,
        stringsAsFactors = FALSE
      ),
      file.path(output_dir, paste0("mice_completed_columns_gamma_", gsub("\\.", "p", gamma), ".csv")),
      row.names = FALSE
    )
    
    cat("  MICE completed columns:", length(eligible_cols), "\n")
  }
  
  write.csv(
    missingness_summary(dat, numeric_cols),
    file.path(output_dir, paste0("mice_missingness_after_gamma_", gsub("\\.", "p", gamma), ".csv")),
    row.names = FALSE
  )
  
  write.csv(
    dat,
    file.path(output_dir, "analysis_dataset_after_preprocessing_and_mice.csv"),
    row.names = FALSE
  )
  
  cat("  Remaining numeric missing values after MICE:", sum(is.na(dat[numeric_cols])), "\n\n")
  
  dat
}

# -----------------------------
# 4) Data Preprocessing
# -----------------------------

read_input_data <- function(path) {
  dat <- read.csv(
    path,
    sep = ";",
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
  
  first_name <- names(dat)[1]
  first_col <- dat[[1]]
  
  looks_like_index <- first_name %in% c("", "X", "...1", "Unnamed: 0") ||
    identical(first_col, seq_len(nrow(dat))) ||
    identical(first_col, seq(0, nrow(dat) - 1))
  
  if (looks_like_index && !(USER_COL %in% first_name)) {
    dat[[1]] <- NULL
  }
  
  dat
}

preprocess_data <- function(dat) {
  if (!(USER_COL %in% names(dat))) {
    stop("USER_COL not found: ", USER_COL, call. = FALSE)
  }
  
  if (!(Y_COL %in% names(dat))) {
    stop("Y_COL not found: ", Y_COL, call. = FALSE)
  }
  
  if (!(MISS_COL %in% names(dat))) {
    stop("MISS_COL not found: ", MISS_COL, call. = FALSE)
  }
  
  dat <- dat[dat[[USER_COL]] != "jmatdC5x", , drop = FALSE]
  
  if ("gender" %in% names(dat)) {
    dat$gender <- as.character(dat$gender)
    dat$gender[dat$gender == "2"] <- "1"
  }
  
  sensors <- c(
    "calls", "receivedmb", "sentmb", "distance", "steps",
    "movement", "light", "avg_temperature", "avg_rain",
    "usage_calls", "usage_receivedmb", "usage_sentmb",
    "usage_distance", "usage_steps", "usage_movement", "usage_light"
  )
  
  prefixes <- c(
    "peak_hour_",
    "trough_hour_",
    "peak_to_trough_",
    "first_active_hour_",
    "last_active_hour_"
  )
  
  discard <- as.vector(outer(prefixes, sensors, paste0))
  
  dat <- dat[, setdiff(names(dat), discard), drop = FALSE]
  
  dat[[Y_COL]] <- as.integer(as.character(dat[[Y_COL]]))
  dat[[MISS_COL]] <- as.numeric(dat[[MISS_COL]])
  dat[[USER_COL]] <- as.character(dat[[USER_COL]])
  
  if (!USE_MICE_IMPUTATION) {
    dat <- median_impute_numeric(
      dat,
      exclude_cols = c(
        USER_COL,
        Y_COL,
        MISS_COL,
        WEIGHT_COL,
        "coverage",
        "window_quality"
      )
    )
  }
  
  dat
}

# -----------------------------
# 5) Coverage and Quality Weights
# -----------------------------

add_window_quality_weights <- function(dat, gamma, output_dir) {
  coverage <- 1 - as.numeric(dat[[MISS_COL]]) / WINDOW_LENGTH
  
  dat$coverage <- pmin(pmax(coverage, 0), 1)
  
  dat <- dat[is.finite(dat$coverage), , drop = FALSE]
  
  if (isTRUE(all.equal(gamma, 0))) {
    dat <- dat[dat$coverage >= MIN_COVERAGE, , drop = FALSE]
    dat$window_quality <- 1
    filtering_note <- paste0("coverage >= ", MIN_COVERAGE)
  } else {
    dat$window_quality <- pmax(dat$coverage^gamma, MIN_QUALITY)
    filtering_note <- "no coverage filtering"
  }
  
  n_windows <- ave(rep(1, nrow(dat)), dat[[USER_COL]], FUN = sum)
  
  dat <- dat[n_windows >= MIN_WINDOWS_PER_USER, , drop = FALSE]
  
  if (nrow(dat) == 0) {
    stop("No observations remain after filtering/weighting.", call. = FALSE)
  }
  
  quality_sum <- ave(dat$window_quality, dat[[USER_COL]], FUN = sum)
  raw_w <- dat$window_quality / quality_sum
  
  scale_factor <- nrow(dat) / length(unique(dat[[USER_COL]]))
  
  dat[[WEIGHT_COL]] <- raw_w * scale_factor
  
  dat <- dat[
    is.finite(dat[[WEIGHT_COL]]) & dat[[WEIGHT_COL]] > 0,
    ,
    drop = FALSE
  ]
  
  rownames(dat) <- NULL
  
  diagnostic <- dat %>%
    group_by(.data[[USER_COL]]) %>%
    summarise(
      n_windows = n(),
      mean_coverage = mean(.data[["coverage"]], na.rm = TRUE),
      min_coverage = min(.data[["coverage"]], na.rm = TRUE),
      max_coverage = max(.data[["coverage"]], na.rm = TRUE),
      total_weight = sum(.data[[WEIGHT_COL]], na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(n_windows, mean_coverage)
  
  write.csv(
    diagnostic,
    file.path(output_dir, "window_weight_diagnostics_by_user.csv"),
    row.names = FALSE
  )
  
  cat("After missingness filtering and weighting\n")
  cat("  gamma:", gamma, "\n")
  cat("  filtering rule:", filtering_note, "\n")
  cat("  observations:", nrow(dat), "\n")
  cat("  users:", length(unique(dat[[USER_COL]])), "\n")
  cat(
    "  coverage min/median/max:",
    round(min(dat$coverage), 3),
    round(median(dat$coverage), 3),
    round(max(dat$coverage), 3),
    "\n"
  )
  cat(
    "  windows per user min/median/max:",
    min(diagnostic$n_windows),
    median(diagnostic$n_windows),
    max(diagnostic$n_windows),
    "\n"
  )
  cat(
    "  total weight per user min/median/max:",
    round(min(diagnostic$total_weight), 3),
    round(median(diagnostic$total_weight), 3),
    round(max(diagnostic$total_weight), 3),
    "\n\n"
  )
  
  dat
}

# -----------------------------
# 6) Feature Selection
# -----------------------------

get_candidate_features <- function(dat) {
  protected <- unique(c(
    USER_COL,
    Y_COL,
    MISS_COL,
    WEIGHT_COL,
    "coverage",
    "window_quality",
    "window_identifier",
    FIXED_COVARIATES_CONT,
    FIXED_COVARIATES_CAT
  ))
  
  numeric_cols <- names(dat)[vapply(dat, is.numeric, logical(1))]
  
  features <- setdiff(numeric_cols, protected)
  
  features <- features[
    vapply(
      features,
      function(f) {
        x <- dat[[f]]
        ux <- unique(x[is.finite(x)])
        length(ux) >= 3 &&
          is.finite(sd(x, na.rm = TRUE)) &&
          sd(x, na.rm = TRUE) > 0
      },
      logical(1)
    )
  ]
  
  if (is.finite(MAX_FEATURES_FOR_TESTING)) {
    features <- head(features, MAX_FEATURES_FOR_TESTING)
  }
  
  features
}

# -----------------------------
# 7) Within-Between Design
# -----------------------------

build_within_between_design <- function(dat, features) {
  features <- intersect(features, names(dat))
  fixed_cont <- intersect(FIXED_COVARIATES_CONT, names(dat))
  fixed_cat <- intersect(FIXED_COVARIATES_CAT, names(dat))
  
  needed <- unique(c(
    USER_COL,
    Y_COL,
    WEIGHT_COL,
    features,
    fixed_cont,
    fixed_cat
  ))
  
  dd <- dat[, needed, drop = FALSE]
  dd <- dd[stats::complete.cases(dd), , drop = FALSE]
  
  if (nrow(dd) == 0) {
    return(list(status = "empty_after_complete_cases"))
  }
  
  n_by_user <- ave(rep(1, nrow(dd)), dd[[USER_COL]], FUN = sum)
  
  dd <- dd[n_by_user >= MIN_OBS_PER_USER_MODEL, , drop = FALSE]
  
  if (nrow(dd) == 0) {
    return(list(status = "no_users_with_repeated_observations"))
  }
  
  dd$.user <- factor(dd[[USER_COL]])
  dd$.y <- as.integer(dd[[Y_COL]])
  dd$.w <- as.numeric(dd[[WEIGHT_COL]])
  
  if (length(unique(dd$.y)) < 2) {
    return(list(status = "outcome_has_single_class"))
  }
  
  safe_features <- make.unique(safe_name(features), sep = "_")
  names(safe_features) <- features
  
  feature_map <- data.frame(
    feature = character(),
    safe_feature = character(),
    within_term = character(),
    between_term = character(),
    stringsAsFactors = FALSE
  )
  
  skipped <- data.frame(
    feature = character(),
    reason = character(),
    stringsAsFactors = FALSE
  )
  
  for (f in features) {
    x <- as.numeric(dd[[f]])
    
    if (length(unique(x[is.finite(x)])) < 3) {
      skipped <- rbind(
        skipped,
        data.frame(feature = f, reason = "low_variation")
      )
      next
    }
    
    mu_by_user <- tapply(
      seq_along(x),
      dd$.user,
      function(ix) {
        weighted_mean(x[ix], dd$.w[ix])
      }
    )
    
    mu_i <- as.numeric(mu_by_user[as.character(dd$.user)])
    
    within_raw <- x - mu_i
    within_sd <- weighted_sd(within_raw, dd$.w)
    between_sd <- weighted_sd(mu_i, dd$.w)
    
    if (!is.finite(within_sd) || within_sd < 1e-8) {
      skipped <- rbind(
        skipped,
        data.frame(feature = f, reason = "no_within_variation")
      )
      next
    }
    
    if (!is.finite(between_sd) || between_sd < 1e-8) {
      skipped <- rbind(
        skipped,
        data.frame(feature = f, reason = "no_between_variation")
      )
      next
    }
    
    base <- paste0("wb_", safe_features[[f]])
    within_term <- paste0(base, "_within_z")
    between_term <- paste0(base, "_between_z")
    
    dd[[within_term]] <- weighted_z(within_raw, dd$.w)
    dd[[between_term]] <- weighted_z(mu_i, dd$.w)
    
    feature_map <- rbind(
      feature_map,
      data.frame(
        feature = f,
        safe_feature = safe_features[[f]],
        within_term = within_term,
        between_term = between_term,
        stringsAsFactors = FALSE
      )
    )
  }
  
  fixed_terms <- character()
  
  for (cov in fixed_cont) {
    term <- paste0("cov_", safe_name(cov), "_z")
    dd[[term]] <- weighted_z(as.numeric(dd[[cov]]), dd$.w)
    fixed_terms <- c(fixed_terms, term)
  }
  
  for (cov in fixed_cat) {
    term <- paste0("cov_", safe_name(cov))
    dd[[term]] <- factor(dd[[cov]])
    
    if (length(unique(dd[[term]])) > 1) {
      fixed_terms <- c(fixed_terms, term)
    }
  }
  
  list(
    status = "ok",
    data = dd,
    feature_map = feature_map,
    skipped = skipped,
    fixed_terms = fixed_terms
  )
}

# -----------------------------
# 8) GLMM Fitting with Profile Likelihood CIs
# -----------------------------

fit_glmer_collect_warnings <- function(formula, data, nAGQ = 0) {
  warn <- character()
  
  fit <- withCallingHandlers(
    glmer(
      formula = formula,
      data = data,
      family = binomial(link = "logit"),
      weights = .w,
      nAGQ = nAGQ,
      control = glmerControl(
        optimizer = "bobyqa",
        optCtrl = list(maxfun = MAXFUN)
      )
    ),
    warning = function(w) {
      warn <<- c(warn, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  
  list(
    fit = fit,
    warnings = unique(warn)
  )
}

extract_fixed_effect_with_profile_ci <- function(fit, term) {
  cf <- coef(summary(fit))
  
  if (!(term %in% rownames(cf))) {
    return(c(
      estimate = NA_real_,
      se = NA_real_,
      z = NA_real_,
      p = NA_real_,
      ci_lo = NA_real_,
      ci_hi = NA_real_
    ))
  }
  
  out <- cf[term, c("Estimate", "Std. Error", "z value", "Pr(>|z|)")]
  names(out) <- c("estimate", "se", "z", "p")
  
  ci_profile <- tryCatch(
    {
      ci_mat <- confint(fit, method = "profile", oldNames = FALSE)
      ci_vals <- ci_mat[term, ]
      c(ci_lo = ci_vals[1], ci_hi = ci_vals[2])
    },
    error = function(e) {
      warning(
        "Profile CI failed for term '", term,
        "'; falling back to Wald CI. Error: ", conditionMessage(e)
      )
      c(
        ci_lo = out["estimate"] - 1.96 * out["se"],
        ci_hi = out["estimate"] + 1.96 * out["se"]
      )
    }
  )
  
  c(out, ci_profile)
}

random_intercept_sd <- function(fit) {
  vc <- as.data.frame(VarCorr(fit))
  
  val <- vc$sdcor[
    vc$grp == ".user" &
      vc$var1 == "(Intercept)"
  ]
  
  if (length(val) == 0) {
    return(NA_real_)
  }
  
  as.numeric(val[1])
}

fit_one_feature_glmer <- function(dat, feature) {
  design <- build_within_between_design(dat, feature)
  
  if (!identical(design$status, "ok")) {
    return(data.frame(
      feature = feature,
      status = design$status,
      stringsAsFactors = FALSE
    ))
  }
  
  fmap <- design$feature_map
  
  if (nrow(fmap) == 0) {
    reason <- if (nrow(design$skipped) > 0) {
      design$skipped$reason[1]
    } else {
      "feature_skipped"
    }
    
    return(data.frame(
      feature = feature,
      status = reason,
      stringsAsFactors = FALSE
    ))
  }
  
  dd <- design$data
  
  terms <- c(
    fmap$within_term[1],
    fmap$between_term[1],
    design$fixed_terms
  )
  
  formula <- as.formula(
    paste(".y ~", paste(terms, collapse = " + "), "+ (1 | .user)")
  )
  
  fit_obj <- tryCatch(
    fit_glmer_collect_warnings(
      formula,
      dd,
      nAGQ = NAGQ_SCREENING
    ),
    error = function(e) e
  )
  
  if (inherits(fit_obj, "error")) {
    return(data.frame(
      feature = feature,
      status = "error",
      error = conditionMessage(fit_obj),
      stringsAsFactors = FALSE
    ))
  }
  
  fit <- fit_obj$fit
  
  w_eff <- extract_fixed_effect_with_profile_ci(fit, fmap$within_term[1])
  b_eff <- extract_fixed_effect_with_profile_ci(fit, fmap$between_term[1])
  
  conv_msg <- fit@optinfo$conv$lme4$messages
  
  if (is.null(conv_msg)) {
    conv_msg <- "ok"
  } else {
    conv_msg <- paste(conv_msg, collapse = "; ")
  }
  
  data.frame(
    feature = feature,
    status = "ok",
    n_obs = nrow(dd),
    n_users = length(unique(dd$.user)),
    n_events = sum(dd$.y == 1, na.rm = TRUE),
    
    estimate_within = w_eff["estimate"],
    se_within = w_eff["se"],
    z_within = w_eff["z"],
    p_within = w_eff["p"],
    CI95_within_lo = w_eff["ci_lo"],
    CI95_within_hi = w_eff["ci_hi"],
    OR_within_1SD = exp(w_eff["estimate"]),
    CI95_OR_within_lo = exp(w_eff["ci_lo"]),
    CI95_OR_within_hi = exp(w_eff["ci_hi"]),
    
    estimate_between = b_eff["estimate"],
    se_between = b_eff["se"],
    z_between = b_eff["z"],
    p_between = b_eff["p"],
    CI95_between_lo = b_eff["ci_lo"],
    CI95_between_hi = b_eff["ci_hi"],
    OR_between_1SD = exp(b_eff["estimate"]),
    CI95_OR_between_lo = exp(b_eff["ci_lo"]),
    CI95_OR_between_hi = exp(b_eff["ci_hi"]),
    
    random_intercept_sd = random_intercept_sd(fit),
    singular = isSingular(fit, tol = 1e-4),
    convergence = conv_msg,
    warnings = paste(fit_obj$warnings, collapse = " | "),
    formula = paste(deparse(formula), collapse = " "),
    stringsAsFactors = FALSE
  )
}

run_univariate_screening <- function(dat, features) {
  rows <- vector("list", length(features))
  
  for (i in seq_along(features)) {
    cat(sprintf("[%d/%d] %s\n", i, length(features), features[i]))
    
    rows[[i]] <- fit_one_feature_glmer(dat, features[i])
  }
  
  res <- bind_rows(rows)
  
  if ("p_within" %in% names(res)) {
    res$q_within_BH <- p.adjust(res$p_within, method = "BH")
  }
  
  if ("p_between" %in% names(res)) {
    res$q_between_BH <- p.adjust(res$p_between, method = "BH")
  }
  
  res
}

# -----------------------------
# 9) Final Multivariable GLMM with Profile CIs
# -----------------------------

fit_final_glmer <- function(dat, selected_features) {
  if (length(selected_features) == 0) {
    stop("No selected features for final model.", call. = FALSE)
  }
  
  design <- build_within_between_design(dat, selected_features)
  
  if (!identical(design$status, "ok")) {
    stop("Final design failed: ", design$status, call. = FALSE)
  }
  
  if (nrow(design$feature_map) == 0) {
    stop("No valid within-between terms in the final design.", call. = FALSE)
  }
  
  dd <- design$data
  
  fixed_terms <- c(
    design$feature_map$within_term,
    design$feature_map$between_term,
    design$fixed_terms
  )
  
  formula <- as.formula(
    paste(
      ".y ~",
      paste(fixed_terms, collapse = " + "),
      "+ (1 | .user)"
    )
  )
  
  fit_obj <- fit_glmer_collect_warnings(
    formula,
    dd,
    nAGQ = NAGQ_FINAL
  )
  
  fit <- fit_obj$fit
  
  cf <- as.data.frame(coef(summary(fit)))
  cf$term <- rownames(cf)
  rownames(cf) <- NULL
  
  names(cf)[names(cf) == "Estimate"] <- "estimate"
  names(cf)[names(cf) == "Std. Error"] <- "se"
  names(cf)[names(cf) == "z value"] <- "z"
  names(cf)[names(cf) == "Pr(>|z|)"] <- "p"
  
  cf_profile <- tryCatch(
    {
      ci_mat <- confint(fit, method = "profile", oldNames = FALSE)
      cf$CI95_lo <- ci_mat[cf$term, 1]
      cf$CI95_hi <- ci_mat[cf$term, 2]
      cf
    },
    error = function(e) {
      warning(
        "Profile CI computation failed for final model; using Wald CIs. Error: ",
        conditionMessage(e)
      )
      cf$CI95_lo <- cf$estimate - 1.96 * cf$se
      cf$CI95_hi <- cf$estimate + 1.96 * cf$se
      cf
    }
  )
  
  cf_profile <- cf_profile %>%
    mutate(
      OR = exp(estimate),
      CI95_OR_lo = exp(CI95_lo),
      CI95_OR_hi = exp(CI95_hi)
    ) %>%
    select(
      term,
      estimate,
      se,
      z,
      p,
      CI95_lo,
      CI95_hi,
      OR,
      CI95_OR_lo,
      CI95_OR_hi
    )
  
  list(
    fit = fit,
    table = cf_profile,
    data = dd,
    feature_map = design$feature_map,
    skipped = design$skipped,
    formula = formula,
    warnings = fit_obj$warnings
  )
}

# -----------------------------
# 10) Visualization Functions
# -----------------------------

pretty_feature_label <- function(x) {
  feature_dict <- c(
    "mean_night_avg_temperature" = "Night temperature mean",
    "mean_usage_light" = "Phone light use mean",
    "mean_day_receivedmb" = "Daytime received data mean",
    "max_distance_from_home" = "Max distance from home"
  )
  
  x <- as.character(x)
  
  out <- ifelse(
    x %in% names(feature_dict),
    feature_dict[x],
    x
  )
  
  out <- gsub("_", " ", out)
  out <- trimws(out)
  substr(out, 1, 1) <- toupper(substr(out, 1, 1))
  
  out
}

feature_group <- function(feat) {
  f <- tolower(as.character(feat))
  
  if (grepl("receivedmb|sentmb", f)) return("Mobile data")
  if (grepl("distance|radius_of_gyration|centroid|home_stay", f)) return("Mobility")
  if (grepl("steps", f)) return("Steps")
  if (grepl("movement", f)) return("Movement")
  if (grepl("light", f)) return("Light")
  if (grepl("calls", f)) return("Calls")
  if (grepl("temperature|rain", f)) return("Weather")
  
  "Other"
}

wrap_label <- function(x, width = FIG_LABEL_WIDTH) {
  vapply(
    as.character(x),
    function(z) paste(strwrap(z, width = width), collapse = "\n"),
    character(1)
  )
}

save_publication_plot <- function(p, outfile, width, height) {
  outfile_base <- tools::file_path_sans_ext(outfile)
  
  ggsave(
    filename = paste0(outfile_base, ".png"),
    plot = p,
    width = width,
    height = height,
    units = "in",
    dpi = 600,
    bg = "white",
    limitsize = FALSE
  )
  
  ggsave(
    filename = paste0(outfile_base, ".tiff"),
    plot = p,
    width = width,
    height = height,
    units = "in",
    dpi = 600,
    compression = "lzw",
    bg = "white",
    limitsize = FALSE
  )
  
  ggsave(
    filename = paste0(outfile_base, ".pdf"),
    plot = p,
    width = width,
    height = height,
    units = "in",
    device = grDevices::cairo_pdf,
    bg = "white",
    limitsize = FALSE
  )
  
  if (requireNamespace("svglite", quietly = TRUE)) {
    ggsave(
      filename = paste0(outfile_base, ".svg"),
      plot = p,
      width = width,
      height = height,
      units = "in",
      device = svglite::svglite,
      bg = "white",
      limitsize = FALSE
    )
  }
}

plot_volcano_within_between <- function(screening, outfile, top_n_labels = 10) {
  make_effect_df <- function(effect) {
    estimate_col <- paste0("estimate_", effect)
    p_col <- paste0("p_", effect)
    q_col <- paste0("q_", effect, "_BH")
    
    has_q <- q_col %in% names(screening)
    
    screening %>%
      filter(
        status == "ok",
        is.finite(.data[[estimate_col]]),
        is.finite(.data[[p_col]])
      ) %>%
      mutate(
        effect = effect,
        effect_label = case_when(
          effect == "within" ~ "Within-person effect",
          effect == "between" ~ "Between-person effect",
          TRUE ~ effect
        ),
        estimate = .data[[estimate_col]],
        p_value = .data[[p_col]],
        neglog10p = -log10(pmax(.data[[p_col]], 1e-300)),
        group = vapply(feature, feature_group, character(1)),
        abs_est = abs(.data[[estimate_col]]),
        score = neglog10p * (abs_est + 0.10),
        fdr_sig = if (has_q) .data[[q_col]] <= FDR_ALPHA else FALSE
      )
  }
  
  d <- bind_rows(
    make_effect_df("within"),
    make_effect_df("between")
  ) %>%
    mutate(
      effect_label = factor(
        effect_label,
        levels = c("Within-person effect", "Between-person effect")
      )
    )
  
  if (nrow(d) == 0) {
    warning("No valid rows for volcano plot.")
    return(NULL)
  }
  
  d <- d %>%
    group_by(effect_label) %>%
    arrange(desc(score), .by_group = TRUE) %>%
    mutate(
      label = if_else(
        row_number() <= min(top_n_labels, n()),
        wrap_label(pretty_feature_label(feature), width = FIG_LABEL_WIDTH),
        NA_character_
      )
    ) %>%
    ungroup()
  
  group_levels <- sort(unique(d$group))
  group_cols <- setNames(
    grDevices::hcl.colors(length(group_levels), palette = "Dark 3"),
    group_levels
  )
  
  x_max <- max(abs(d$estimate), na.rm = TRUE)
  y_max <- max(d$neglog10p, na.rm = TRUE)
  
  if (!is.finite(x_max) || x_max == 0) x_max <- 1
  if (!is.finite(y_max) || y_max == 0) y_max <- 1
  
  p <- ggplot(
    d,
    aes(x = estimate, y = neglog10p)
  ) +
    geom_point(
      aes(fill = group, size = fdr_sig),
      shape = 21,
      colour = "black",
      stroke = 0.30,
      alpha = 0.90
    ) +
    scale_fill_manual(
      values = group_cols,
      name = "Sensor family"
    ) +
    scale_size_manual(
      values = c(`FALSE` = 3.0, `TRUE` = 4.4),
      guide = "none"
    ) +
    geom_vline(
      xintercept = 0,
      linetype = "dashed",
      colour = "grey40",
      linewidth = 0.55
    ) +
    geom_hline(
      yintercept = -log10(0.05),
      linetype = "dashed",
      colour = "grey40",
      linewidth = 0.55
    ) +
    ggrepel::geom_label_repel(
      data = filter(d, !is.na(label)),
      aes(label = label, fill = group),
      colour = "black",
      fontface = "bold",
      size = FIG_LABEL_SIZE,
      show.legend = FALSE,
      seed = 123
    ) +
    facet_wrap(~ effect_label, nrow = 1) +
    labs(
      title = "Weighted GLMM volcano plot",
      x = "GLMM coefficient (log-odds per +1 SD)",
      y = expression(-log[10](p-value))
    ) +
    theme_minimal(base_size = FIG_BASE_SIZE) +
    theme(
      plot.title = element_text(face = "bold", hjust = 0.5),
      strip.text = element_text(face = "bold"),
      axis.title = element_text(face = "bold"),
      legend.position = "bottom"
    )
  
  save_publication_plot(p, outfile, width = 15.0, height = 8.2)
  
  p
}

plot_within_between_map <- function(screening, outfile) {
  d <- screening %>%
    filter(
      status == "ok",
      is.finite(estimate_within),
      is.finite(estimate_between),
      is.finite(p_within),
      is.finite(p_between)
    ) %>%
    mutate(
      min_p = pmin(p_within, p_between, na.rm = TRUE),
      neglog10_min_p = -log10(pmax(min_p, 1e-300)),
      score = neglog10_min_p * (abs(estimate_within) + abs(estimate_between) + 0.10),
      group = vapply(feature, feature_group, character(1)),
      label = ifelse(
        rank(-score, ties.method = "first") <= 20,
        wrap_label(pretty_feature_label(feature), width = FIG_LABEL_WIDTH),
        NA_character_
      )
    )
  
  if (nrow(d) == 0) {
    warning("No valid rows for within-between map.")
    return(NULL)
  }
  
  p <- ggplot(
    d,
    aes(
      x = estimate_within,
      y = estimate_between,
      colour = neglog10_min_p
    )
  ) +
    geom_point(alpha = 0.85, size = 3.6) +
    geom_vline(
      xintercept = 0,
      linetype = "dashed",
      colour = "grey40"
    ) +
    geom_hline(
      yintercept = 0,
      linetype = "dashed",
      colour = "grey40"
    ) +
    ggrepel::geom_text_repel(
      aes(label = label),
      max.overlaps = Inf,
      size = 4,
      fontface = "bold",
      show.legend = FALSE
    ) +
    labs(
      title = "Weighted GLMM within vs between effects",
      x = "Within-person coefficient",
      y = "Between-person coefficient",
      colour = expression(-log[10](minimum~p))
    ) +
    theme_minimal(base_size = FIG_BASE_SIZE) +
    theme(
      plot.title = element_text(face = "bold", hjust = 0.5),
      axis.title = element_text(face = "bold")
    )
  
  save_publication_plot(p, outfile, width = 11, height = 9)
  
  p
}

# -----------------------------
# 11) Main Workflow
# -----------------------------

run_analysis_for_gamma <- function(gamma) {
  gamma_tag <- gsub("\\.", "p", as.character(gamma))
  
  output_dir <- file.path(
    BASE_OUTPUT_DIR,
    paste0("gamma_", gamma_tag)
  )
  
  dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
  
  cat("\n============================================================\n")
  cat("Running analysis for gamma =", gamma, "\n")
  cat("Outputs:", output_dir, "\n")
  cat("============================================================\n\n")
  
  cat("Reading input file:", INPUT_FILE, "\n")
  
  dat_raw <- read_input_data(INPUT_FILE)
  dat <- preprocess_data(dat_raw)
  
  dat <- apply_mice_imputation(
    dat = dat,
    gamma = gamma,
    output_dir = output_dir
  )
  
  dat <- add_window_quality_weights(
    dat = dat,
    gamma = gamma,
    output_dir = output_dir
  )
  
  write.csv(
    dat,
    file.path(output_dir, "analysis_dataset_after_filtering_and_weights.csv"),
    row.names = FALSE
  )
  
  candidate_features <- get_candidate_features(dat)
  
  cat("Candidate features:", length(candidate_features), "\n")
  
  writeLines(
    candidate_features,
    file.path(output_dir, "candidate_features.txt")
  )
  
  screening <- run_univariate_screening(
    dat = dat,
    features = candidate_features
  )
  
  write.csv(
    screening,
    file.path(output_dir, "glmer_univariate_screening.csv"),
    row.names = FALSE
  )
  
  screening_ok <- screening %>%
    filter(
      status == "ok",
      is.finite(p_within)
    ) %>%
    arrange(p_within)
  
  write.csv(
    screening_ok,
    file.path(output_dir, "glmer_univariate_screening_ranked_by_within.csv"),
    row.names = FALSE
  )
  
  plot_volcano_within_between(
    screening = screening,
    outfile = file.path(output_dir, "volcano_glmer_within_between.png"),
    top_n_labels = 10
  )
  
  plot_within_between_map(
    screening = screening,
    outfile = file.path(output_dir, "within_between_effect_map.png")
  )
  
  if (USE_FIXED_FINAL_FEATURES) {
    selected_features <- FINAL_FEATURES_FIXED[
      FINAL_FEATURES_FIXED %in% candidate_features
    ]
    
    missing_final <- setdiff(
      FINAL_FEATURES_FIXED,
      selected_features
    )
    
    if (length(missing_final) > 0) {
      warning(
        "Some fixed final features were not found: ",
        paste(missing_final, collapse = ", ")
      )
    }
  } else {
    selected_features <- head(
      screening_ok$feature,
      TOP_N_FINAL
    )
  }
  
  writeLines(
    selected_features,
    file.path(output_dir, "selected_features_for_final_model.txt")
  )
  
  cat("Selected features for final model:\n")
  print(selected_features)
  
  if (length(selected_features) > 0) {
    final <- fit_final_glmer(
      dat = dat,
      selected_features = selected_features
    )
    
    write.csv(
      final$table,
      file.path(output_dir, "glmer_final_model_fixed_effects.csv"),
      row.names = FALSE
    )
    
    write.csv(
      final$feature_map,
      file.path(output_dir, "glmer_final_model_feature_map.csv"),
      row.names = FALSE
    )
    
    write.csv(
      final$skipped,
      file.path(output_dir, "glmer_final_model_skipped_features.csv"),
      row.names = FALSE
    )
    
    saveRDS(
      final$fit,
      file.path(output_dir, "glmer_final_model.rds")
    )
    
    saveRDS(
      final,
      file.path(output_dir, "glmer_final_model_full_object.rds")
    )
    
    sink(file.path(output_dir, "glmer_final_model_summary.txt"))
    
    cat("Gamma:", gamma, "\n\n")
    cat("Formula:\n")
    print(final$formula)
    
    cat("\nWarnings:\n")
    print(final$warnings)
    
    cat("\nSkipped features:\n")
    print(final$skipped)
    
    cat("\nModel summary:\n")
    print(summary(final$fit))
    
    cat("\nFixed effects with profile likelihood CIs:\n")
    print(final$table)
    
    cat("\nFeature map:\n")
    print(final$feature_map)
    
    cat("\nRandom effects variance:\n")
    print(VarCorr(final$fit))
    
    cat("\nSingular fit:", isSingular(final$fit, tol = 1e-4), "\n")
    
    sink()
  }
  
  sink(file.path(output_dir, "session_info.txt"))
  print(sessionInfo())
  sink()
  
  cat("\nDone for gamma =", gamma, "\n")
  cat("Outputs saved in:", output_dir, "\n\n")
  
  invisible(TRUE)
}

# -----------------------------
# 12) Run All Gammas
# -----------------------------

cat("\n============================================================\n")
cat("Starting Publication Analysis Pipeline\n")
cat("============================================================\n\n")

for (gamma in GAMMA_VALUES) {
  tryCatch(
    run_analysis_for_gamma(gamma),
    error = function(e) {
      cat("\nERROR for gamma =", gamma, "\n")
      cat(conditionMessage(e), "\n\n")
    }
  )
}

cat("\n============================================================\n")
cat("All sensitivity analyses completed.\n")
cat("Results saved in:", BASE_OUTPUT_DIR, "\n")
cat("============================================================\n")
