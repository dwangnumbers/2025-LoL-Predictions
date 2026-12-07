d <- read.csv("data/games.csv")
cat("rows", nrow(d), "unique ids", length(unique(d$gameId)), "\n")
dupe <- d[d$gameId %in% d$gameId[duplicated(d$gameId)],]
cat("dupe rows identical?", nrow(unique(dupe)) , "of", nrow(dupe), "\n")
d <- d[!duplicated(d$gameId),]
m <- d$gameDuration/60
print(quantile(m, c(0,.001,.01,.02,.05,.1,.25,.5,.75,.9,.99,1)))
h <- table(cut(m, breaks=c(0,3,5,10,15,16,18,20,21,22,25,30,35,40,45,50,60,80)))
print(h)
# first-objective distributions
for (v in c("firstBlood","firstTower","firstInhibitor","firstBaron","firstDragon","firstRiftHerald")) {
  cat(v, ": "); print(round(prop.table(table(d[[v]])),4))
}
# creation time range
ct <- as.POSIXct(d$creationTime/1000, origin="1970-01-01", tz="UTC")
print(range(ct))
# short games
s <- d[m < 15,]
cat("under 15 min:", nrow(s), "\n"); print(table(cut(s$gameDuration/60, c(0,3,4,5,10,15))))
print(head(s[order(s$gameDuration), c("gameDuration","winner","firstBlood","firstTower","t1_towerKills","t2_towerKills")],10))
# win rate given first objective (blue = team1)
for (v in c("firstBlood","firstTower","firstDragon","firstRiftHerald","firstBaron","firstInhibitor")) {
  x <- d[d[[v]]>0 & m>=15,]
  cat(sprintf("%-16s team taking it wins: %.3f  (n=%d)\n", v, mean(x[[v]]==x$winner), nrow(x)))
}
