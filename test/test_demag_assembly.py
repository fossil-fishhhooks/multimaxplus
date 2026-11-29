"""Check the actual general-field assembly with CPU scalar fields, without CUDA."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_predictor_replaces_only_demag(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    root = Path(__file__).resolve().parents[1]
    source = (root / "src/physics/effectivefield.cpp").read_text()
    body = source[source.index("static Field effectiveField("):source.index("FM_FieldQuantity effectiveFieldQuantity")]
    # Compile the real assembly code with lightweight fields/evaluators. Each
    # contribution has a different value; counters catch omissions/double calls.
    check = tmp_path / "assembly.cpp"
    check.write_text(STUBS + body + MAIN)
    executable = tmp_path / "assembly"
    subprocess.run([compiler, "-std=c++17", str(check), "-o", str(executable)], check=True)
    subprocess.run([str(executable)], check=True)


STUBS = r'''
#include <array>
#include <cassert>
struct Field {
  std::array<double, 8> v;
  Field(double value = 0) {v.fill(value);}
  void operator+=(const Field& other) {for(int i=0;i<8;++i)v[i]+=other.v[i];}
};
struct StepCheckpoint { double operator()(){return 0;} };
struct Timings {double exchange=0,otherFields=0,fieldAdd=0,external=0,demag=0;};
Timings timings;
Timings& stepTimings(){return timings;}
struct Session {int rank()const{return 0;}int size()const{return 2;}};
struct World {Session session()const{return {};} double time()const{return 2;}};
struct Size {int x=4,y=2,z=1;};
struct Grid {Size size()const{return {};}};
struct PhysicalSlab {int firstCell=0,localCells=4;PhysicalSlab(int,int,int,int,int){}};
int demagCalls=0,predictedCalls=0,otherCalls=0;
struct Stray {Field evalLocalSlab(){++demagCalls;return Field(5);}};
struct Ferromagnet {
  Grid grid()const{return {};}
  World* world()const{static World w;return &w;}
  Stray* getStrayField(const Ferromagnet*)const{static Stray s;return &s;}
  bool isSublattice()const{return false;}
};
struct DemagExtrapolator {Field eval(double t){assert(t==2);++predictedCalls;return Field(7);}};
void addToSlab(Field& h,int,const Field& x,int first,int count){for(int i=first;i<first+count;++i)h.v[i]+=x.v[i];}
Field evalExchangeField(const Ferromagnet*){return Field(1);}
Field evalExchangeFieldLocalSlab(const Ferromagnet*){return Field(1);}
Field evalDemagField(const Ferromagnet*){++demagCalls;return Field(5);}
#define OTHER(NAME, ZERO, VALUE) \
 bool ZERO(const Ferromagnet*){return false;} \
 Field NAME(const Ferromagnet*){++otherCalls;return Field(VALUE);}
OTHER(evalAnisotropyField,anisotropyAssuredZero,2)
OTHER(evalExternalField,externalFieldAssuredZero,3)
OTHER(evalDmiField,inhomoDmiAssuredZero,4)
OTHER(evalMagnetoelasticField,magnetoelasticAssuredZero,6)
OTHER(evalInHomogeneousAfmExchangeField,inHomoAfmExchangeAssuredZero,8)
OTHER(evalHomogeneousAfmExchangeField,homoAfmExchangeAssuredZero,9)
OTHER(evalHomoDmiField,homoDmiAssuredZero,10)
OTHER(evalAtmExchangeField,atmExchangeAssuredZero,11)
bool demagFieldAssuredZero(const Ferromagnet*){return false;}
'''

MAIN = r'''
int main(){
  Ferromagnet m; DemagExtrapolator p;
  for(bool local : {false,true}){
    demagCalls=predictedCalls=otherCalls=0;
    Field result=evalEffectiveFieldRk(&m,local,&p);
    assert(demagCalls==0 && predictedCalls==1 && otherCalls==7);
    for(int i=0;i<(local?4:8);++i) assert(result.v[i]==53);
    if(local)for(int i=4;i<8;++i)assert(result.v[i]==1);
  }
  for(bool local : {false,true}){
    demagCalls=predictedCalls=otherCalls=0;
    Field result=local ? evalEffectiveFieldLocalSlab(&m) : evalEffectiveField(&m);
    assert(demagCalls==1 && predictedCalls==0 && otherCalls==7);
    for(int i=0;i<(local?4:8);++i)assert(result.v[i]==51);
  }
}
'''
