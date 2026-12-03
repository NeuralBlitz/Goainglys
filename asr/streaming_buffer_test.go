package asr
import "testing"
func TestStreamingRejectsInvalidDecoder(t *testing.T){
 if tokens,ok:=NewStreamingASR(nil).ProcessChunk(make([]float64,500));ok||tokens!=nil{t.Fatal("nil decoder must not decode")}
 if _,ok:=NewStreamingASR(NewBeamSearchDecoder(2,nil)).ProcessChunk(make([]float64,500));ok{t.Fatal("empty vocabulary must not decode")}
}
func TestStreamingBoundsAudioAndContext(t *testing.T){
 dec:=NewBeamSearchDecoder(1,[]string{"a","b"})
 s:=NewStreamingASR(dec)
 s.Config.ContextSize=1
 _,ok:=s.ProcessChunk(make([]float64,maxStreamingSamples+100))
 if !ok {t.Fatal("large chunk was not processed")}
 if len(s.Buffer)!=maxStreamingSamples{t.Fatalf("buffer length %d",len(s.Buffer))}
 if len(s.Context)>1{t.Fatalf("context length %d",len(s.Context))}
}