# Base R implementation, signed losses in basis points. The threshold
# has just enough mass to fill the tail after all smaller observations.
args <- commandArgs(trailingOnly=TRUE)
n <- as.integer(args[3])
m <- as.integer(args[4])
w <- as.integer(args[5])
k <- as.integer(args[6])
r <- matrix(readBin(args[1], "integer", n*m, size=2, endian="little"), n, m)
rolling <- compiler::cmpfun(function(x,w,k) {
    offset <- 1L-min(x)
    x <- x+offset
    freq <- tabulate(x[seq_len(w)], nbins=max(x))
    cut <- which(cumsum(freq)>=k)[1L]
    below <- x[seq_len(w)]
    below <- below[below<cut]
    total <- sum(below)
    count <- length(below)
    y <- integer(length(x)-w+1L)
    y[1] <- k*offset-total-(k-count)*cut
    for (i in seq_len(length(x)-w)) {
        a <- x[i]
        b <- x[i+w]
        freq[a] <- freq[a]-1L
        freq[b] <- freq[b]+1L
        if (a<cut) {count <- count-1L; total <- total-a}
        if (b<cut) {count <- count+1L; total <- total+b}
        while (count>=k) {
            cut <- cut-1L
            count <- count-freq[cut]
            total <- total-freq[cut]*cut
        }
        while (count+freq[cut]<k) {
            count <- count+freq[cut]
            total <- total+freq[cut]*cut
            cut <- cut+1L
        }
        y[i+1L] <- k*offset-total-(k-count)*cut
    }
    y
})
for (i in 0:9) {
    start <- proc.time()[["elapsed"]]
    y <- as.vector(vapply(seq_len(m),function(j)rolling(r[,j],w,k),integer(n-w+1L)))
    elapsed <- proc.time()[["elapsed"]]-start
    if (i>0) cat(sprintf("%.0f %.0f\n",elapsed*1e9,sum(y*((seq_along(y)-1L)%%13L+1L))))
}
writeBin(y,args[2],size=4,endian="little")
