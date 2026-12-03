package asr
import "testing"
func TestResampleEmptyAndIdentity(t *testing.T) {
 a:=&Audio{SampleRate:16000,Channels:1}
 b:=a.Resample(8000)
 if b.SampleRate!=8000 || len(b.Samples)!=0 {t.Fatalf("empty resample %+v",b)}
 a.Samples=[]float64{1,2,3}
 c:=a.Resample(16000)
 c.Samples[0]=99
 if a.Samples[0]!=1 {t.Fatal("identity resample aliased input")}
}
func TestResampleVeryShortSignal(t *testing.T){
 a:=&Audio{SampleRate:48000,Channels:1,Samples:[]float64{0.5}}
 b:=a.Resample(8000)
 if len(b.Samples)!=1 || b.Samples[0]!=0.5{t.Fatalf("short resample: %v",b.Samples)}
}
func TestResampleRejectsInvalidRates(t *testing.T){
 for _,v:=range []struct{source,target int}{{0,8000},{16000,0},{-1,16000},{16000,-1}}{
  func(){defer func(){if recover()==nil{t.Errorf("allowed invalid rates %+v",v)}}()
   (&Audio{SampleRate:v.source,Samples:[]float64{1}}).Resample(v.target)}()
 }
}