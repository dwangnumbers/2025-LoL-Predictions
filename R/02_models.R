# 02_models.R: what is each early objective worth, and does that change as the game goes on?
suppressPackageStartupMessages({library(sandwich); library(lmtest)})
A <- readRDS("out/analysis.rds"); d <- A$d
expit <- function(z) 1 / (1 + exp(-z))
set.seed(2025)

# ---------- Model A: additive team-relative logit ----------
fA <- blue_win ~ x_firstBlood + x_firstTower + x_firstDragon + x_firstRiftHerald
mA <- glm(fA, family = binomial, data = d)
rob <- coeftest(mA, vcov = vcovHC(mA, type = "HC1"))
print(rob)

# ---------- Asymmetry: is an objective worth the same to blue and red? ----------
for (v in A$early) { d[[paste0("b_", v)]] <- as.integer(d[[v]] == 1); d[[paste0("r_", v)]] <- as.integer(d[[v]] == 2) }
fS <- blue_win ~ b_firstBlood + r_firstBlood + b_firstTower + r_firstTower +
  b_firstDragon + r_firstDragon + b_firstRiftHerald + r_firstRiftHerald
mS <- glm(fS, family = binomial, data = d)
cat("\nSplit-by-side model:\n"); print(round(coef(mS), 3))
lr_asym <- anova(mA, mS, test = "LRT"); print(lr_asym)

# ---------- Additivity: full factorial of the four early objectives ----------
d$cell <- interaction(d$firstBlood, d$firstTower, d$firstDragon, d$firstRiftHerald, drop = TRUE)
mF <- glm(blue_win ~ cell, family = binomial, data = d)
lr_add <- anova(mA, mF, test = "LRT"); print(lr_add)
cat(sprintf("AIC additive %.1f, factorial %.1f; BIC additive %.1f, factorial %.1f\n",
            AIC(mA), AIC(mF), BIC(mA), BIC(mF)))
# pairwise interactions only
mP <- glm(blue_win ~ (x_firstBlood + x_firstTower + x_firstDragon + x_firstRiftHerald)^2, family = binomial, data = d)
print(anova(mA, mP, test = "LRT")); print(round(summary(mP)$coefficients, 4))

# ---------- Trades: games where the two teams split tower and dragon ----------
trade <- function(a, b) {  # team that took a, opponent took b
  s <- d[(d[[a]] == 1 & d[[b]] == 2) | (d[[a]] == 2 & d[[b]] == 1), ]
  w <- ifelse(s[[a]] == 1, s$blue_win, 1 - s$blue_win)
  c(n = nrow(s), win = mean(w), se = sqrt(mean(w) * (1 - mean(w)) / nrow(s)))
}
objs <- A$early
cat("\nTrades (row team took row objective, opponent took column objective): win rate of row team\n")
for (a in objs) for (b in objs) if (a != b) { t <- trade(a, b); cat(sprintf("%-16s vs %-16s n=%5d win=%.3f (se %.3f)\n", a, b, t["n"], t["win"], t["se"])) }

# ---------- Decay: value of each early objective given the game is still alive at minute T ----------
Ts <- 15:45
dec <- do.call(rbind, lapply(Ts, function(T) {
  s <- d[d$minutes >= T, ]
  m <- glm(fA, family = binomial, data = s)
  V <- vcovHC(m, type = "HC1"); b <- coef(m); se <- sqrt(diag(V))
  data.frame(T = T, n = nrow(s), term = names(b), b = b, se = se)
}))
dec <- dec[dec$term != "(Intercept)", ]
dec$p <- expit(dec$b); dec$lo <- expit(dec$b - 1.96 * dec$se); dec$hi <- expit(dec$b + 1.96 * dec$se)
print(dec[dec$T %in% c(15, 20, 25, 30, 35, 40, 45), c("T", "n", "term", "p", "lo", "hi")], row.names = FALSE)

saveRDS(list(mA = mA, rob = rob, mS = mS, lr_asym = lr_asym, mF = mF, lr_add = lr_add, mP = mP, dec = dec),
        "out/models.rds")
