suppressPackageStartupMessages({library(sandwich)})
A <- readRDS("out/analysis.rds"); d <- A$d
# factor-coded main effects vs +/-1 coding
for (v in A$early) d[[paste0("f_", v)]] <- factor(d[[v]], levels = c(0,1,2))
mA <- glm(blue_win ~ x_firstBlood + x_firstTower + x_firstDragon + x_firstRiftHerald, binomial, d)
mM <- glm(blue_win ~ f_firstTower + f_firstDragon + f_firstRiftHerald + x_firstBlood, binomial, d)
print(anova(mA, mM, test="LRT")); print(round(coef(mM),3))
cat("none counts in sample:\n"); print(sapply(A$early, function(v) sum(d[[v]]==0)))
# model-free trade check over landmarks
split <- d[(d$firstTower==1 & d$firstDragon==2) | (d$firstTower==2 & d$firstDragon==1),]
split$dragon_team_win <- ifelse(split$firstDragon==1, split$blue_win, 1-split$blue_win)
for (T in seq(15,45,5)) { s <- split[split$minutes>=T,]; p <- mean(s$dragon_team_win); cat(sprintf("T=%d n=%d dragon-team win %.3f (se %.3f)\n", T, nrow(s), p, sqrt(p*(1-p)/nrow(s)))) }
# mechanism: does the first-dragon team end with more dragons, more so in long games?
d$fd_team_dragon_adv <- ifelse(d$firstDragon==1, d$dragonDiff, ifelse(d$firstDragon==2, -d$dragonDiff, NA))
d$ft_team_tower_adv  <- ifelse(d$firstTower==1, d$towerDiff, ifelse(d$firstTower==2, -d$towerDiff, NA))
d$band <- cut(d$minutes, c(15,20,25,30,35,40,45,80), right=FALSE)
print(aggregate(cbind(fd_team_dragon_adv) ~ band, d, mean))
# total dragons per game by band
d$totdrag <- d$t1_dragonKills + d$t2_dragonKills
print(aggregate(totdrag ~ band, d, mean))
