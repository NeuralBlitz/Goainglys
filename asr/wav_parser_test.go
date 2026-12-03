package asr
import(
 "bytes"
 "encoding/binary"
 "math"
 "os"
 "path/filepath"
 "testing"
)
func makePCMTestWAV(t *testing.T, channels,bits int, frames []int16) []byte{
 t.Helper()
 var body bytes.Buffer
 body.WriteString("WAVE")
 body.WriteString("fmt ");_ = binary.Write(&body,binary.LittleEndian,uint32(16))
 for _,value:=range []uint16{1,uint16(channels)}{_ = binary.Write(&body,binary.LittleEndian,value)}
 _ = binary.Write(&body,binary.LittleEndian,uint32(16000))
 _ = binary.Write(&body,binary.LittleEndian,uint32(16000*channels*(bits/8)))
 _ = binary.Write(&body,binary.LittleEndian,uint16(channels*(bits/8)))
 _ = binary.Write(&body,binary.LittleEndian,uint16(bits))
 body.WriteString("LIST")
 _ = binary.Write(&body,binary.LittleEndian,uint32(3))
 body.Write([]byte{1,2,3,0})
 body.WriteString("data")
 _ = binary.Write(&body,binary.LittleEndian,uint32(len(frames)*2))
 for _,f:=range frames{_ = binary.Write(&body,binary.LittleEndian,f)}
 var wav bytes.Buffer
 wav.WriteString("RIFF")
 _ = binary.Write(&wav,binary.LittleEndian,uint32(body.Len()))
 wav.Write(body.Bytes())
 return wav.Bytes()
}
func TestLoadWAVDownmixesStereoAndSkipsOtherChunks(t *testing.T){
 path:=filepath.Join(t.TempDir(),"stereo.wav")
 data:=makePCMTestWAV(t,2,16,[]int16{32767,-32768,0,16384})
 if err:=os.WriteFile(path,data,0600);err!=nil{t.Fatal(err)}
 a,err:=LoadWAV(path);if err!=nil{t.Fatal(err)}
 if a.Channels!=1||a.SampleRate!=16000||len(a.Samples)!=2{t.Fatalf("unexpected decoded format %#v",a)}
 if math.Abs(a.Samples[0])>0.001||math.Abs(a.Samples[1]-0.25)>0.001{t.Fatalf("bad mono downmix %v",a.Samples)}
}
func TestLoadWAVRejectsTruncatedInputs(t *testing.T){
 full:=makePCMTestWAV(t,1,16,[]int16{123,456})
 for _,cut:=range []int{0,3,9,20,len(full)-1}{
  path:=filepath.Join(t.TempDir(),"bad.wav")
  if err:=os.WriteFile(path,full[:cut],0600);err!=nil{t.Fatal(err)}
  if _,err:=LoadWAV(path);err==nil{t.Errorf("accepted %d-byte truncated WAV",cut)}
 }
}