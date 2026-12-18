package main
import "testing"
func TestClearInMemoryDatabase(t *testing.T){
 db:=NewVectorDB(2,EuclideanDistance)
 if err:=db.Insert("x",[]float64{1,2},nil);err!=nil{t.Fatal(err)}
 if err:=db.Clear();err!=nil{t.Fatal(err)}
 if db.Count()!=0||db.index.enterNode!=nil{t.Fatal("Clear did not reset in-memory database")}
}
func TestClearPersistentDatabaseFailsWithoutMutation(t *testing.T){
 dir:=t.TempDir()
 db,err:=NewPersistentVectorDB(2,EuclideanDistance,dir);if err!=nil{t.Fatal(err)}
 if err:=db.Insert("persistent",[]float64{1,2},nil);err!=nil{t.Fatal(err)}
 if err:=db.Clear();err==nil{t.Fatal("persistent Clear incorrectly succeeded")}
 if db.Count()!=1{t.Fatal("failed Clear mutated records")}
 if err:=db.Close();err!=nil{t.Fatal(err)}
 reopened,err:=NewPersistentVectorDB(2,EuclideanDistance,dir);if err!=nil{t.Fatal(err)}
 defer reopened.Close()
 if reopened.Count()!=1{t.Fatal("persistent record disappeared")}
}