package asr
import ("math";"testing")
func TestPreEmphasisOnEmptyAudio(t *testing.T){
 a:=&Audio{}
 a.PreEmphasis(0.97)
 if len(a.Samples)!=0 {t.Fatal("empty input changed")}
}
func TestPreEmphasisSimpleSignal(t *testing.T){
 a:=&Audio{Samples:[]float64{1,2,3}}
 a.PreEmphasis(0.5)
 want:=[]float64{0.5,1.5,2}
 for i,v:=range want{if math.Abs(a.Samples[i]-v)>1e-12{t.Fatalf("sample%d got%g",i,a.Samples[i])}}
}
func TestPreEmphasisRejectsNonfinite(t *testing.T){
 func(){defer func(){if recover()==nil{t.Fatal("expected NaN rejection")}}();(&Audio{Samples:[]float64{1}}).PreEmphasis(math.NaN())}()
}