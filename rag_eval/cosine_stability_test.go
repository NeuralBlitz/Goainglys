package main
import ("math";"testing")
func TestCosineSimilarityExtremeFiniteEmbeddings(t *testing.T){
 x:=[]float64{1e308,1e308}
 y:=[]float64{1e308,1e308}
 z:=[]float64{-1e308,-1e308}
 if got:=CosineSimilarityEmbedding(x,y);math.Abs(got-1)>1e-12{t.Fatalf("equal got %v",got)}
 if got:=CosineSimilarityEmbedding(x,z);math.Abs(got+1)>1e-12{t.Fatalf("opposite got %v",got)}
}
func TestCosineSimilarityEmptyAndNonfinite(t *testing.T){
 for _,v:=range []struct{a,b []float64}{
  {nil,nil},{[]float64{0,0},[]float64{1,0}},{[]float64{math.Inf(1)},[]float64{1}},
 } {
  if got:=CosineSimilarityEmbedding(v.a,v.b); got!=0 {t.Fatalf("invalid input scored %v",got)}
 }
}