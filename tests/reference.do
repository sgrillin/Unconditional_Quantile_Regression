clear
set more off
which rifreg
set obs 120
gen double x = mod(_n,7)
gen double z = mod(_n,3)==1
gen double y = floor(_n/4) + x
foreach p in 25 50 90 {
    local opts ""
    if `p'==90 local opts "width(2.5) norobust"
    rifreg y x z, quantile(`p') retain(r`p') generate(q`p' d`p') `opts'
    foreach v in _cons x z {
        display "REF " `p' " `v' " %22.16g _b[`v'] " " %22.16g _se[`v']
    }
}
describe q25 d25 r25
list q25 d25 in 25, noobs
replace y = y/7 + _n/101
rifreg y x z, quantile(50) generate(qd dd)
foreach v in _cons x z {
    display "REF decimal `v' " %22.16g _b[`v'] " " %22.16g _se[`v']
}
display %22.16g qd[5]
gen id = _n
set seed 1729
rifreg y x z, quantile(50) bootstrap reps(10)
foreach v in _cons x z {
    display "REF boot `v' " %22.16g _b[`v'] " " %22.16g _se[`v']
}
set seed 1729
forvalues j = 1/10 {
    preserve
    bsample
    forvalues k = 1/120 {
        display "ROW " id[`k']
    }
    restore
}
