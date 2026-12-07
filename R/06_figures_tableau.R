# 06_figures_tableau.R: Tableau-ready game-level data and the paper's figures
A <- readRDS("out/analysis.rds"); d <- A$d
L <- readRDS("out/landmark.rds"); P <- readRDS("out/predict.rds")
dir.create("figures", showWarnings = FALSE); dir.create("tableau", showWarnings = FALSE)
lab <- c(firstBlood = "First blood", firstTower = "First tower", firstDragon = "First dragon", firstRiftHerald = "First Rift Herald")

# ---- Tableau: one row per game x objective (drives the interactive "game still going at minute T" view) ----
long <- do.call(rbind, lapply(names(lab), function(v) data.frame(
  game_id = d$gameId, game_minutes = round(d$minutes, 2), objective = lab[[v]],
  taken_by = ifelse(d[[v]] == 1, "Blue", ifelse(d[[v]] == 2, "Red", "Nobody")),
  taker_won = ifelse(d[[v]] == 0, NA, as.integer(d[[v]] == d$winner)),
  winner_side = ifelse(d$winner == 1, "Blue", "Red"))))
write.csv(long, "tableau/games_by_objective.csv", row.names = FALSE, na = "")

# trade matrix: row team took row objective, opponent took column objective
objs <- names(lab)
tm <- do.call(rbind, lapply(objs, function(a) do.call(rbind, lapply(setdiff(objs, a), function(b) {
  s <- d[(d[[a]] == 1 & d[[b]] == 2) | (d[[a]] == 2 & d[[b]] == 1), ]
  w <- ifelse(s[[a]] == 1, s$blue_win, 1 - s$blue_win)
  data.frame(your_team_took = lab[[a]], enemy_took = lab[[b]], games = nrow(s), your_win_rate = round(mean(w), 4)) }))))
write.csv(tm, "tableau/objective_trades.csv", row.names = FALSE)

# ---- figures ----
cols <- c("First blood" = "#8C8C8C", "First tower" = "#1F77B4", "First dragon" = "#D62728", "First Rift Herald" = "#9467BD")
cv <- L$curves
fig1 <- function() {
  par(mar = c(4.2, 4.6, 1, 1), cex = 0.95)
  plot(NA, xlim = c(15, 45), ylim = c(0.47, 0.68), xlab = "Game still in progress at minute T",
       ylab = "Win probability for the team that took it", las = 1)
  abline(h = 0.5, lty = 3, col = "grey50"); abline(v = L$pt_cross, lty = 2, col = "grey60")
  for (o in names(cols)) { s <- cv[cv$objective == o, ]
    polygon(c(s$minute, rev(s$minute)), c(s$lo95, rev(s$hi95)), col = adjustcolor(cols[o], 0.18), border = NA)
    lines(s$minute, s$win_prob, col = cols[o], lwd = 2.2) }
  legend("topright", legend = names(cols), col = cols, lwd = 2.2, bty = "n")
}
pdf("figures/fig1_landmark.pdf", 6.5, 4); fig1(); dev.off()
png("figures/fig1_landmark.png", 1300, 800, res = 200); fig1(); dev.off()

g <- L$gap
pdf("figures/fig2_gap.pdf", 6.5, 3.6); par(mar = c(4.2, 4.6, 1, 1), cex = 0.95)
plot(NA, xlim = c(15, 45), ylim = range(c(g$lo95, g$hi95)), las = 1, xlab = "Game still in progress at minute T",
     ylab = expression(hat(beta)[dragon](T) - hat(beta)[tower](T)))
polygon(c(g$minute, rev(g$minute)), c(g$lo95, rev(g$hi95)), col = "grey85", border = NA)
lines(g$minute, g$dragon_minus_tower, lwd = 2.2); abline(h = 0, lty = 3); abline(v = L$pt_cross, lty = 2, col = "grey40")
dev.off()

tc <- L$trade_curve
pdf("figures/fig3_split.pdf", 6.5, 3.6); par(mar = c(4.2, 4.6, 1, 1), cex = 0.95)
plot(NA, xlim = c(15, 45), ylim = c(0.44, 0.58), las = 1, xlab = "Game still in progress at minute T",
     ylab = "Win rate of the first-dragon team")
polygon(c(tc$minute, rev(tc$minute)), c(tc$lo95, rev(tc$hi95)), col = adjustcolor("#D62728", 0.18), border = NA)
lines(tc$minute, tc$dragon_team_win, lwd = 2.2, col = "#D62728"); abline(h = 0.5, lty = 3)
dev.off()

cal <- P$cal
pdf("figures/fig4_calibration.pdf", 3.6, 3.6); par(mar = c(4.2, 4.4, 1, 1), cex = 0.9)
plot(cal$pred, cal$obs, pch = 19, xlim = c(0.1, 0.9), ylim = c(0.1, 0.9), las = 1,
     xlab = "Mean predicted (out of fold)", ylab = "Observed blue win rate"); abline(0, 1, lty = 3)
dev.off()

# ---- preview of the Tableau dashboard (3 panels) ----
png("figures/tableau_dashboard_sketch.png", 2400, 1350, res = 200)
layout(matrix(c(1, 1, 2, 3), 2, 2, byrow = FALSE), widths = c(1.35, 1))
par(oma = c(0, 0, 2.2, 0)); fig1()
title(main = "What is an early objective worth as the game goes on?", outer = TRUE, cex.main = 1.25)
T0 <- 35; s <- d[d$minutes >= T0, ]
wr <- sapply(names(lab), function(v) { x <- s[s[[v]] > 0, ]; mean(x[[v]] == x$winner) })
par(mar = c(4, 9, 2.5, 1)); bp <- barplot(rev(wr), horiz = TRUE, las = 1, xlim = c(0.4, 0.62), xpd = FALSE,
  col = rev(cols[lab]), names.arg = rev(lab), main = paste0("Slider: games still going at minute ", T0), xlab = "Raw win rate of the team that took it")
abline(v = 0.5, lty = 3); text(rev(wr), bp, sprintf("%.1f%%", 100 * rev(wr)), pos = 4, cex = 0.85)
tmM <- xtabs(your_win_rate ~ your_team_took + enemy_took, tm)[lab, lab]; diag(tmM) <- NA
par(mar = c(5.5, 9, 2.5, 1))
image(1:4, 1:4, t(tmM[4:1, ]), col = hcl.colors(20, "Blue-Red 3", rev = TRUE), zlim = c(0.3, 0.7), axes = FALSE,
      xlab = "", ylab = "", main = "Trades: your win rate (row) vs enemy (column)")
axis(1, 1:4, lab, las = 2, cex.axis = 0.75); axis(2, 1:4, rev(lab), las = 1, cex.axis = 0.75)
for (i in 1:4) for (j in 1:4) if (!is.na(tmM[5 - j, i])) text(i, j, sprintf("%.0f%%", 100 * tmM[5 - j, i]), cex = 0.85)
mtext("Enemy took", side = 1, line = 4.3, cex = 0.7)
dev.off()
cat("wrote tableau csvs and figures\n"); print(tm)
