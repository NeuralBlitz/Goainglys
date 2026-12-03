package main
import ("math";"testing")
func TestResponseTimeMetricsAvoidsDivisionByZero(t *testing.T){
 for _,c:=range []struct{sec float64;tokens int}{{0,100},{-1,100},{1,0},{1,-1},{math.NaN(),9}}{
  m:=CalculateResponseTimeMetrics(c.sec,c.tokens)
  if math.IsInf(m.TotalLatency,0)||math.IsNaN(m.TotalLatency)||
   math.IsInf(m.TokensPerSecond,0)||math.IsNaN(m.TokensPerSecond)||
   math.IsInf(m.TimePerToken,0)||math.IsNaN(m.TimePerToken){
   t.Fatalf("invalid metrics for %#v: %#v",c,m)
  }
 }
 valid:=CalculateResponseTimeMetrics(2,20)
 if math.Abs(valid.TokensPerSecond-10)>1e-10 || math.Abs(valid.TimePerToken-0.1)>1e-10 {
  t.Fatalf("unexpected valid throughput: %#v",valid)
 }
}