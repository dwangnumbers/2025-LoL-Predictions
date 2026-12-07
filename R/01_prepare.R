# 01_prepare.R: clean the EUW ranked games and build team-relative features
# Input : data/games.csv (Kaggle "(LoL) League of Legends Ranked Games", datasnaek, CC0)
# Output: out/analysis.rds

raw <- read.csv("data/games.csv")
n_raw <- nrow(raw)

# 1. Exact duplicate rows share a gameId; keep one copy.
d <- raw[!duplicated(raw$gameId), ]
n_dedup <- nrow(d)

# 2. Remakes (about 3 minutes) and other sub-15-minute games are not played-out games.
d$minutes <- d$gameDuration / 60
n_short <- sum(d$minutes < 15)
d <- d[d$minutes >= 15, ]

# Team 1 is treated as blue side (Riot teamId 100), following the API's team order.
d$blue_win <- as.integer(d$winner == 1)

# Team-relative coding of each "first" objective, from blue's point of view:
# +1 = blue took it first, -1 = red took it first, 0 = nobody took it.
rel <- function(v) ifelse(v == 1, 1, ifelse(v == 2, -1, 0))
early <- c("firstBlood", "firstTower", "firstDragon", "firstRiftHerald")
late  <- c("firstBaron", "firstInhibitor")
for (v in c(early, late)) d[[paste0("x_", v)]] <- rel(d[[v]])

# End-of-game differences (these are outcomes of the game, used only to show leakage)
d$towerDiff  <- d$t1_towerKills - d$t2_towerKills
d$inhibDiff  <- d$t1_inhibitorKills - d$t2_inhibitorKills
d$baronDiff  <- d$t1_baronKills - d$t2_baronKills
d$dragonDiff <- d$t1_dragonKills - d$t2_dragonKills
d$heraldDiff <- d$t1_riftHeraldKills - d$t2_riftHeraldKills

meta <- list(n_raw = n_raw, n_dedup = n_dedup, n_short = n_short, n = nrow(d),
             start = min(d$creationTime), end = max(d$creationTime))
saveRDS(list(d = d, meta = meta, early = early, late = late), "out/analysis.rds")
cat(sprintf("raw %d, deduplicated %d, dropped <15 min %d, analysis sample %d\n",
            n_raw, n_dedup, n_short, nrow(d)))
cat(sprintf("blue win rate %.4f\n", mean(d$blue_win)))
