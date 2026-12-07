# 05_landmark.R: landmark analysis. For each minute T, keep games still in progress at T and
# re-estimate what each first objective is worth. Bootstrap the dragon-minus-tower gap and the crossover minute.
suppressPackageStartupMessages(library(sandwich))
A <- readRDS("out/analysis.rds"); d <- A$d
set.seed(2025)
X <- cbind(1, as.matrix(d[, paste0("x_", A$early)])); y <- d$blue_win; mins <- d$minutes
Ts <- 15:45; B <- 300
fit <- function(idx) glm.fit(X[idx, ], y[idx], family = binomial())$coefficients
lab <- c("First blood", "First tower", "First dragon", "First Rift Herald")

# point estimates with robust SEs
curves <- do.call(rbind, lapply(Ts, function(T) {
  s <- d[mins >= T, ]
  m <- glm(blue_win ~ x_firstBlood + x_firstTower + x_firstDragon + x_firstRiftHerald, binomial, s)
  b <- coef(m)[-1]; se <- sqrt(diag(vcovHC(m, type = "HC1")))[-1]
  data.frame(objective = lab, minute = T, games_still_alive = nrow(s), log_odds = b, se = se,
             win_prob = plogis(b), lo95 = plogis(b - 1.96 * se), hi95 = plogis(b + 1.96 * se))
}))
row.names(curves) <- NULL

# bootstrap: resample games, refit at every landmark (same resample across T so curves are joint)
boot_gap <- matrix(NA, B, length(Ts)); cross <- rep(NA, B)
for (b in 1:B) {
  idx <- sample.int(nrow(d), replace = TRUE)
  g <- sapply(Ts, function(T) { ii <- idx[mins[idx] >= T]; cf <- fit(ii); cf[4] - cf[3] })  # dragon - tower
  boot_gap[b, ] <- g
  k <- which(g > 0)[1]
  cross[b] <- if (is.na(k)) NA else if (k == 1) Ts[1] else Ts[k - 1] + (0 - g[k - 1]) / (g[k] - g[k - 1])
}
pt_gap <- sapply(Ts, function(T) { cf <- fit(which(mins >= T)); cf[4] - cf[3] })
k <- which(pt_gap > 0)[1]; pt_cross <- Ts[k - 1] + (0 - pt_gap[k - 1]) / (pt_gap[k] - pt_gap[k - 1])
gap <- data.frame(minute = Ts, dragon_minus_tower = pt_gap,
                  lo95 = apply(boot_gap, 2, quantile, .025), hi95 = apply(boot_gap, 2, quantile, .975))
cross_ci <- quantile(cross, c(.025, .975), na.rm = TRUE)
cat(sprintf("crossover minute %.1f, bootstrap 95%% CI [%.1f, %.1f], %d/%d resamples cross\n",
            pt_cross, cross_ci[1], cross_ci[2], sum(!is.na(cross)), B))
print(gap[gap$minute %% 5 == 0, ], digits = 3)

# trend test: does the tower-minus-dragon gap shrink with T? slope of pt_gap on T, bootstrap CI
slope <- function(g) coef(lm(g ~ Ts))[2]
sl <- apply(boot_gap, 1, slope)
cat(sprintf("gap slope per minute %.4f, 95%% CI [%.4f, %.4f]\n", slope(pt_gap), quantile(sl, .025), quantile(sl, .975)))

# ---- model-free check: games where the teams split first tower and first dragon ----
sp <- d[(d$firstTower == 1 & d$firstDragon == 2) | (d$firstTower == 2 & d$firstDragon == 1), ]
sp$dragon_team_won <- ifelse(sp$firstDragon == 1, sp$blue_win, 1 - sp$blue_win)
trade_curve <- do.call(rbind, lapply(Ts, function(T) { s <- sp[sp$minutes >= T, ]; p <- mean(s$dragon_team_won)
  w <- binom.test(sum(s$dragon_team_won), nrow(s))$conf.int
  data.frame(minute = T, split_games_still_alive = nrow(s), dragon_team_win = p, lo95 = w[1], hi95 = w[2]) }))
print(trade_curve[trade_curve$minute %% 5 == 0, ], digits = 3)

# ---- robustness 1: end-time bands instead of landmarks (conditions on when the game ended) ----
d$band <- cut(d$minutes, c(15, 20, 25, 30, 35, 40, 80), right = FALSE)
bands <- do.call(rbind, lapply(levels(d$band), function(bnd) { s <- d[d$band == bnd, ]
  m <- glm(blue_win ~ x_firstBlood + x_firstTower + x_firstDragon + x_firstRiftHerald, binomial, s)
  data.frame(band = bnd, n = nrow(s), t(round(plogis(coef(m)[-1]), 3))) }))
print(bands)

# ---- robustness 2: only games where both tower and dragon were taken ----
dd <- d[d$firstTower > 0 & d$firstDragon > 0, ]
rb2 <- sapply(c(15, 25, 30, 35, 40), function(T) { s <- dd[dd$minutes >= T, ]
  cf <- coef(glm(blue_win ~ x_firstBlood + x_firstTower + x_firstDragon + x_firstRiftHerald, binomial, s))
  round(plogis(cf[c("x_firstTower", "x_firstDragon")]), 3) })
colnames(rb2) <- c(15, 25, 30, 35, 40); print(rb2)

# ---- robustness 3: probit link ----
rb3 <- sapply(c(15, 30, 40), function(T) { s <- d[d$minutes >= T, ]
  cf <- coef(glm(blue_win ~ x_firstBlood + x_firstTower + x_firstDragon + x_firstRiftHerald, binomial(link = "probit"), s))
  round(cf[c("x_firstTower", "x_firstDragon")], 3) })
colnames(rb3) <- c(15, 30, 40); print(rb3)

# ---- robustness 4: side-specific landmark values (blue took it vs red took it) ----
for (v in A$early) { d[[paste0("b_", v)]] <- as.integer(d[[v]] == 1); d[[paste0("r_", v)]] <- as.integer(d[[v]] == 2) }
rb4 <- sapply(c(15, 30, 40), function(T) { s <- d[d$minutes >= T, ]
  cf <- coef(glm(blue_win ~ x_firstBlood + b_firstTower + r_firstTower + b_firstDragon + r_firstDragon + b_firstRiftHerald + r_firstRiftHerald, binomial, s))
  # value for the taker vs nobody taking: blue taking = +coef, red taking = -coef (from red's view)
  round(c(tower_blue = cf[["b_firstTower"]] - cf[["r_firstTower"]], dragon_blue = cf[["b_firstDragon"]] - cf[["r_firstDragon"]]) / 2, 3) })
colnames(rb4) <- c(15, 30, 40); print(rb4)

saveRDS(list(curves = curves, gap = gap, cross = cross, pt_cross = pt_cross, cross_ci = cross_ci,
             slope = slope(pt_gap), slope_ci = quantile(sl, c(.025, .975)), trade_curve = trade_curve,
             bands = bands, rb2 = rb2, rb3 = rb3, rb4 = rb4, B = B), "out/landmark.rds")
dir.create("tableau", showWarnings = FALSE)
write.csv(curves, "tableau/landmark_curves.csv", row.names = FALSE)
write.csv(gap, "tableau/dragon_minus_tower_gap.csv", row.names = FALSE)
write.csv(trade_curve, "tableau/tower_vs_dragon_split_games.csv", row.names = FALSE)
