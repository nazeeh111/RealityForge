// Minimal CPU player for the generated MJCF. Requires MuJoCo 3.1.6 or
// compatible headers and library. Use only with trusted local XML models.
#include <mujoco/mujoco.h>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

using Model=std::unique_ptr<mjModel, decltype(&mj_deleteModel)>;
using State=std::unique_ptr<mjData, decltype(&mj_deleteData)>;
static void check(bool value,const char* message) {
    if (!value) throw std::runtime_error(message);
}
static int index_of(double x,int n) {
    check(x>=0 && x<n && std::floor(x)==x,"invalid layout index");
    return int(x);
}
int main(int argc,char **argv) try {
    check(argc==2,"Usage: play file.xml > motion.csv");
    char message[2048]={};
    Model m(mj_loadXML(argv[1],nullptr,message,sizeof message),mj_deleteModel);
    check(bool(m),message);
    check(m->nnumeric>=1&&m->numeric_size[0]==8+m->nmocap&&m->nmocap>0&&m->nkey>=3,
          "missing cable metadata");
    const double* p=m->numeric_data+m->numeric_adr[0];
    const int n=index_of(p[1],97),visible=index_of(p[2],n+1),sub=index_of(p[3],1501);
    const int ne=index_of(p[5],m->ntendon+1),a=index_of(p[6],n),b=index_of(p[7],n);
    check(p[0]==1 && m->nq==n*3 && m->nv==n*3 && sub>0 && visible>0 &&
          m->ntendon==ne+3*(m->nnumeric-1),"incompatible cable file");
    const int ng=m->nmocap;
    for(int i=1;i<m->nnumeric;++i) check(m->numeric_size[i]==3,"invalid rest vector");
    State d(mj_makeData(m.get()),mj_deleteData);
    check(bool(d),"failed to allocate MuJoCo state");
    std::printf("time_s");
    for(int i=0;i<visible;i++)std::printf(",%d.x,%d.y,%d.z",i,i,i);
    std::puts("");
    auto write_frame=[&](int f){
        std::printf("%.12g",m->key_time[f]);
        for(int i=0;i<visible*3;i++) {
            check(std::isfinite(d->qpos[i])&&std::abs(d->qpos[i])<100,"divergence");
            std::printf(",%.14g",d->qpos[i]);
        }
        std::puts("");
    };
    for(int f=0;f<2;f++){mj_resetDataKeyframe(m.get(),d.get(),f);write_frame(f);}
    double c=1.,s=0.;
    for(int f=2;f<m->nkey;f++){
        const double *u=m->key_mpos+3*ng*(f-1);
        auto drive=[&](double t){
            for(int i=0;i<ng;i++){
                int node=index_of(p[8+i],n);
                for(int j=0;j<3;j++){
                    const int k=i*3+j;
                    double delta=u[3*ng+k]-u[k], q=u[k]+delta*t;
                    d->mocap_pos[k]=q;
                    d->qpos[3*node+j]=q;
                    d->qvel[3*node+j]=delta/p[4];
                }
            }
        };
        for(int step=0;step<sub;step++){
            drive(double(step)/sub);
            double x=d->qpos[3*b]-d->qpos[3*a],y=d->qpos[3*b+1]-d->qpos[3*a+1];
            double l=std::hypot(x,y);
            if(l>1e-10){c=x/l;s=y/l;}
            for(int i=1;i<m->nnumeric;i++){
                auto r=m->numeric_data+m->numeric_adr[i];
                const double target[3]={c*r[0]-s*r[1],s*r[0]+c*r[1],r[2]};
                for(int j=0;j<3;j++){
                    const int k=2*(ne+(i-1)*3+j);
                    m->tendon_lengthspring[k]=m->tendon_lengthspring[k+1]=target[j];
                }
            }
            mj_step(m.get(),d.get());
        }
        drive(1.);
        write_frame(f);
    }
    for(const auto &w:d->warning) check(!w.number,"MuJoCo integration warning");
    std::fprintf(stderr,"MuJoCo %s: %d frames, %d substeps each\n",mj_versionString(),m->nkey,sub);
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
