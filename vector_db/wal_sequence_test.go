package main
import (
 "bufio"
 "os"
 "path/filepath"
 "testing"
)
func TestWALReplayRejectsDuplicateOrDescendingSequences(t *testing.T){
 for _,tc:=range []struct{name string; seq []uint64}{
  {"duplicate",[]uint64{1,1}},
  {"descending",[]uint64{2,1}},
  {"zero",[]uint64{0}},
 }{
  t.Run(tc.name,func(t *testing.T){
   root:=t.TempDir()
   path:=filepath.Join(root,"vectors.wal")
   f,err:=os.Create(path);if err!=nil{t.Fatal(err)}
   w:=bufio.NewWriter(f)
   store:=&PersistentStore{walWriter:w,walPath:path}
   for _,seq:=range tc.seq{
    if err:=store.writeWALEntry(opDelete,seq,"x",nil,nil);err!=nil{t.Fatal(err)}
   }
   if err:=f.Close();err!=nil{t.Fatal(err)}
   if _,err:=store.ReadWAL(0);err==nil{t.Fatal("accepted out-of-order WAL")}
  })
 }
}
func TestWALReplayAcceptsIncreasingSequences(t *testing.T){
 path:=filepath.Join(t.TempDir(),"vectors.wal")
 f,err:=os.Create(path);if err!=nil{t.Fatal(err)}
 store:=&PersistentStore{walPath:path,walWriter:bufio.NewWriter(f)}
 for _,seq:=range []uint64{5,6,7}{
  if err:=store.writeWALEntry(opDelete,seq,"x",nil,nil);err!=nil{t.Fatal(err)}
 }
 if err:=f.Close();err!=nil{t.Fatal(err)}
 entries,err:=store.ReadWAL(5);if err!=nil{t.Fatal(err)}
 if len(entries)!=2 || entries[0].SeqNum!=6{t.Fatalf("entries %v",entries)}
}