package asr
import ("math";"reflect";"testing")
func TestCTCNoPhantomTokensOnEmptyFrames(t *testing.T){
 probs:=[][]float64{{}, {0,0}, {math.NaN()}, {0.1,0.8,0.1},{0.1,0.7,0.2}, {}, {0.1,0.8,0.1}}
 got:=CTCGreedyDecode(probs,0)
 if !reflect.DeepEqual(got,[]int{1,1}){t.Fatalf("got %v",got)}
}
func TestCTCBlankSeparatesRepeatedLabels(t *testing.T){
 got:=CTCGreedyDecode([][]float64{{0.1,0.9},{0.9,0.1},{0.1,0.9}},0)
 if !reflect.DeepEqual(got,[]int{1,1}){t.Fatalf("blank semantics: %v",got)}
}