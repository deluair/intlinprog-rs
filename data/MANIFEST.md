# Daily industry returns

The source is the staged public Ken French [49 Industry Portfolios, daily](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip) extract at `/tmp/sota-data/ff49_daily_2000_2026.csv`. The supplied vintage ends **2026-10-30**, beginning 2000-01-03. The extract has no upstream download timestamp or weighting metadata. Use the hashes to identify this snapshot. The upstream archive is revised and its raw format and units differ.

There are 6,748 observations, excluding one header, and 50 columns. The first is an increasing YYYYMMDD trading date. The remaining 49 are decimal returns (one basis point is 0.0001). All 330,652 returns are present and on the basis point grid. No filling, resampling or rounding was applied to the stored file.

| Object | SHA-256 |
|---|---|
| ff49_daily_2000_2026.csv | b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951 |
| ff49_daily_2000_2026.csv.gz | 7669d89f280866be3adf11494b3d513ef830010a17d441eb26cf6433fa458817 |

```sh
gzip -n -9 -c /tmp/sota-data/ff49_daily_2000_2026.csv > data/ff49_daily_2000_2026.csv.gz
```
