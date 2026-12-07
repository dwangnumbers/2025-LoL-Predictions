# 04_predict.R: out-of-sample predictive checks, side advantage, and a draft-only model
suppressPackageStartupMessages({library(glmnet); library(jsonlite)})
A <- readRDS("out/analysis.rds"); d <- A$d
set.seed(2025)
K <- 5; fold <- sample(rep(1:K, length.out = nrow(d)))
auc <- function(y, p) { r <- rank(p); n1 <- sum(y); n0 <- length(y) - n1; (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
logloss <- function(y, p) { p <- pmin(pmax(p, 1e-12), 1 - 1e-12); -mean(y * log(p) + (1 - y) * log(1 - p)) }

# ---- side advantage ----
pb <- mean(d$blue_win); se <- sqrt(pb * (1 - pb) / nrow(d))
side <- c(rate = pb, lo = pb - 1.96 * se, hi = pb + 1.96 * se, z = (pb - .5) / se)
first_rates <- sapply(A$early, function(v) c(blue = mean(d[[v]] == 1), red = mean(d[[v]] == 2)))
print(round(side, 4)); print(round(first_rates, 4))

# ---- draft design matrix: champions picked and banned, summoner spells (blue +1, red -1) ----
champ_cols <- c(paste0("t1_champ", 1:5, "id"), paste0("t2_champ", 1:5, "id"))
ban_cols   <- c(paste0("t1_ban", 1:5), paste0("t2_ban", 1:5))
sum_cols   <- grep("_sum[12]$", names(d), value = TRUE)
ids <- sort(unique(unlist(d[, champ_cols])))
mk <- function(cols1, cols2, keys, prefix) {
  M <- matrix(0, nrow(d), length(keys), dimnames = list(NULL, paste0(prefix, keys)))
  idx <- match(keys, keys)
  for (c in cols1) { j <- match(d[[c]], keys); ok <- !is.na(j); M[cbind(which(ok), j[ok])] <- M[cbind(which(ok), j[ok])] + 1 }
  for (c in cols2) { j <- match(d[[c]], keys); ok <- !is.na(j); M[cbind(which(ok), j[ok])] <- M[cbind(which(ok), j[ok])] - 1 }
  M
}
Xpick <- mk(champ_cols[1:5], champ_cols[6:10], ids, "pick_")
bans <- sort(setdiff(unique(unlist(d[, ban_cols])), -1))
Xban <- mk(ban_cols[1:5], ban_cols[6:10], bans, "ban_")
spells <- sort(unique(unlist(d[, sum_cols])))
Xsp <- mk(grep("^t1_.*_sum", sum_cols, value = TRUE), grep("^t2_.*_sum", sum_cols, value = TRUE), spells, "spell_")
Xdraft <- cbind(Xpick, Xban, Xsp)
Xearly <- as.matrix(d[, paste0("x_", A$early)])
Xlate  <- as.matrix(d[, paste0("x_", c(A$early, A$late))])
Xend   <- as.matrix(d[, c("towerDiff", "inhibDiff", "baronDiff", "dragonDiff", "heraldDiff")])

cv_glm <- function(X) {
  p <- numeric(nrow(d))
  for (k in 1:K) { tr <- fold != k
    m <- glm.fit(cbind(1, X[tr, , drop = FALSE]), d$blue_win[tr], family = binomial())
    p[!tr] <- plogis(cbind(1, X[!tr, , drop = FALSE]) %*% m$coefficients) }
  p }
cv_ridge <- function(X) {
  p <- numeric(nrow(d))
  for (k in 1:K) { tr <- fold != k
    m <- cv.glmnet(X[tr, ], d$blue_win[tr], family = "binomial", alpha = 0, nfolds = 5)
    p[!tr] <- predict(m, X[!tr, ], s = "lambda.min", type = "response") }
  p }
y <- d$blue_win
preds <- list(
  "Side only (constant)"              = rep(NA, nrow(d)),
  "Draft: picks, bans, spells (ridge)" = cv_ridge(Xdraft),
  "Early first objectives (logit)"     = cv_glm(Xearly),
  "Early objectives + draft (ridge)"   = cv_ridge(cbind(Xearly * 1, Xdraft)),
  "Early + first baron/inhibitor"      = cv_glm(Xlate),
  "End-of-game objective counts"       = cv_glm(Xend))
for (k in 1:K) preds[[1]][fold == k] <- mean(y[fold != k])
perf <- do.call(rbind, lapply(names(preds), function(n) { p <- preds[[n]]
  data.frame(model = n, auc = auc(y, p), brier = mean((p - y)^2), logloss = logloss(y, p)) }))
print(perf, digits = 4)

# calibration of the early model (deciles of out-of-fold prediction)
pe <- preds[["Early first objectives (logit)"]]
cal <- aggregate(cbind(pred = pe, obs = y) ~ cut(pe, quantile(pe, 0:10 / 10), include.lowest = TRUE), FUN = mean)
names(cal)[1] <- "decile"; print(cal, digits = 3)
saveRDS(list(side = side, first_rates = first_rates, perf = perf, cal = cal), "out/predict.rds")
