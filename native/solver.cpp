// A small XPBD solver. Same entry point for ctypes and WebAssembly. No allocator,
// globals or library imports. All parameters, including the time step, are SI.
namespace {
constexpr int MaxNodes = 96, MaxLinks = 480, MaxBends = 320;
struct V {
    double x, y, z;
    V operator+(V q) const { return {x+q.x, y+q.y, z+q.z}; }
    V operator-(V q) const { return {x-q.x, y-q.y, z-q.z}; }
    V operator*(double s) const { return {x*s, y*s, z*s}; }
    V& operator+=(V q) { return *this = *this+q; }
    V& operator-=(V q) { return *this = *this-q; }
    double dot(V q) const { return x*q.x+y*q.y+z*q.z; }
    double norm() const { return __builtin_sqrt(dot(*this)); }
};
V read(const double *p) { return {p[0],p[1],p[2]}; }
void store(double *p, V v) { p[0]=v.x; p[1]=v.y; p[2]=v.z; }
double smaller(double x, double y) { return x<y ? x:y; }
bool valid(double v, double low, double high) { return v >= low && v <= high; }
bool index(double v, int n) { return valid(v,0,n-1) && v == int(v); }
bool position(V v) { return v.dot(v) < 1e6; }
V normal(V v, V fallback = {1,0,0}) {
    double length=v.norm();
    return length>1e-10 ? v*(1/length) : fallback;
}
V rotate(V v, V axis) {
    return {v.x*axis.x-v.y*axis.y,v.x*axis.y+v.y*axis.x,v.z};
}
struct Link {
    int a,b;
    double length,alpha,lambda;
    int kind;
    void solve(V *x, const double *w) {
        V v=x[b]-x[a];
        double d=v.norm(), sum=w[a]+w[b];
        if(d<1e-10 || sum==0) return;
        double step=(length-d-alpha*lambda)/(sum+alpha);
        if(kind==1) step=smaller(step,-lambda);
        lambda+=step;
        V r=v*(step/d);
        x[a]-=r*w[a];
        x[b]+=r*w[b];
    }
};
// A centerline curvature proxy. b - ((1-u) a + u c) is zero on a
// straight segment with the specified ratio of lengths.
struct Bend {
    int a,b,c;
    double u,alpha;
    V rest,lambda;
    void solve(V *x, const double *w, V axis) {
        double v=1-u;
        double sum=v*v*w[a]+w[b]+u*u*w[c];
        if(sum==0) return;
        V diff=x[b]-x[a]*v-x[c]*u-rotate(rest,axis);
        V r=(diff+lambda*alpha)*(-1/(sum+alpha));
        lambda+=r;
        x[a]-=r*(v*w[a]);
        x[b]+=r*w[b];
        x[c]-=r*(u*w[c]);
    }
};
// Position-level Coulomb bound against a static obstacle. Kinematic grips
// take priority. Contacts are diagnostic bits, never force estimates.
void project(V &p,V old,V n,double gap,double mu) {
    V move=p-old;
    V tangent=move-n*move.dot(n);
    double d=tangent.norm();
    p+=n*gap;
    if(d>1e-12) p-=tangent*smaller(1., mu*gap/d);
}
double unit(double x) { return x<0 ? 0 : x>1 ? 1 : x; }
V cross(V a,V b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
void mark(double &bits,int flag) { bits=int(bits)|flag; }

// Closest points on two finite segments. Adjacent spans share a node
// and cannot be subjected to an independent separating constraint.
void separate(Link e,Link f,V *x,const double *w,double *bits,double radius) {
    const int a=e.a,b=e.b,c=f.a,d=f.b;
    if(a==c||a==d||b==c||b==d||e.kind==2||f.kind==2) return;
    V u=x[b]-x[a], v=x[d]-x[c], r=x[a]-x[c];
    double l=u.dot(u), m=v.dot(v), uv=u.dot(v), ur=u.dot(r), vr=v.dot(r);
    if(l<1e-15 || m<1e-15) return;
    double denom=l*m-uv*uv;
    double s=denom>l*m*1e-10 ? unit((uv*vr-ur*m)/denom) : 0;
    double t=unit((uv*s+vr)/m);
    s=unit((uv*t-ur)/l);
    V diff=r+u*s-v*t;
    if(diff.dot(diff)>=4*radius*radius) return;
    double ia=1-s,ic=1-t;
    double sum=w[a]*ia*ia+w[b]*s*s+w[c]*ic*ic+w[d]*t*t;
    if(sum<1.e-12) return;
    V n=normal(diff,normal(cross(u,v),normal(cross(u,{0,0,1}))));
    V step=n*((2*radius-diff.norm())/sum);
    x[a]+=step*(ia*w[a]); x[b]+=step*(s*w[b]);
    x[c]-=step*(ic*w[c]); x[d]-=step*(t*w[d]);
    for(int i=0;i<2;i++) { mark(bits[i?a:b],8); mark(bits[i?c:d],8); }
}

void against_ball(const Link &e,V *x,const V *old,const double *w,double *bits,
                  V center,double combined,double friction) {
    if(e.kind==2) return;
    int a=e.a,b=e.b;
    V d=x[b]-x[a];
    double l=d.dot(d);
    if(l<1e-15) return;
    double t=unit((center-x[a]).dot(d)/l), s=1-t;
    V p=x[a]*s+x[b]*t;
    V delta=p-center;
    if(delta.dot(delta)>=combined*combined) return;
    double sum=s*s*w[a]+t*t*w[b];
    mark(bits[a],4); mark(bits[b],4);
    if(sum<1e-12) return;
    V prev=old[a]*s+old[b]*t;
    V n=normal(delta,normal(prev-center,normal(cross(d,{0,0,1}))));
    V next=p;
    project(next,prev,n,combined-delta.norm(),friction);
    V step=(next-p)*(1/sum);
    x[a]+=step*(w[a]*s); x[b]+=step*(w[b]*t);
}
} // namespace

// Arrays are row-major. Fixed strides are checked in both host bindings.
// scene: dt, substeps, sweeps, damping, gravity, floor, friction, radius,
//        sphere radius, sphere x/y/z, segment collisions, left & right frame ids.
// driver[t,i]: active (0/1), x,y,z. start[2,n,3]. No observed responses.
// link: a,b,rest length,rate,0=bilateral / 1=cord / 2=brace. bend: a,b,c,u,rate,rest x/y/z.
// outputs: [t,n,3] and [t,n] flags: driven=1, plane=2, sphere=4, self=8.
extern "C" int rf_solve(int n,int frames,int ne,int nb,
    const double *scene,const double *start,const double *driver,const double *mass,
    const double *links,const double *bends,double *out,double *flags) {
    if(n<2 || n>MaxNodes || frames<2 || frames>20000 || ne<0 || ne>MaxLinks ||
       nb<0 || nb>MaxBends || !scene || !start || !driver || !mass ||
       (ne && !links) || (nb && !bends) || !out || !flags) return 1;
    if(!valid(scene[0],0.0001,0.1) || !index(scene[1]-1,16) || !index(scene[2]-1,64) ||
       !valid(scene[3],0,1000) || !valid(scene[4],-100,100) ||
       !valid(scene[5],-1000,100) || !valid(scene[6],0,10) ||
       !valid(scene[7],0,1) || !valid(scene[8],0,10) || !position(read(scene+9)) ||
       !index(scene[12],2) || !index(scene[13],n) || !index(scene[14],n)) return 2;
    const int sub=int(scene[1]), iters=int(scene[2]);
    const double h=scene[0]/sub, h2=h*h, damping=1/(1+h*scene[3]);
    const V g={0,0,-scene[4]}, sphere=read(scene+9);
    const double floor=scene[5],mu=scene[6], radius=scene[7], ball=scene[8];
    const bool self=scene[12]>0;
    Link e[MaxLinks];
    Bend bendsData[MaxBends];
    V x[MaxNodes],prev[MaxNodes],old[MaxNodes];
    double w[MaxNodes];
    for(int i=0;i<n;i++) {
        if(!valid(mass[i],1e-5,1e5)) return 3;
        x[i]=read(start+3*(i+n));
        V first=read(start+3*i);
        if(!position(x[i]) || !position(first)) return 3;
        prev[i]=x[i]-(x[i]-first)*(1./sub);
        store(out+3*i,first);
        store(out+3*(i+n),x[i]);
    }
    for(int j=0;j<ne;j++) {
        const double *p=links+5*j;
        if(!index(p[0],n) || !index(p[1],n) || p[0]==p[1] ||
           !valid(p[2],1e-6,100) || !valid(p[3],1e-4,1e12) || !index(p[4],3)) return 4;
        int a=int(p[0]),b=int(p[1]);
        e[j]={a,b,p[2],1/(h2*p[3]),0,int(p[4])};
    }
    for(int j=0;j<nb;j++) {
        const double *p=bends+8*j;
        if(!index(p[0],n)||!index(p[1],n)||!index(p[2],n)||
           p[0]==p[1]||p[1]==p[2]||p[0]==p[2]||
           !valid(p[3],0,1)||!valid(p[4],1e-4,1e12)||!position(read(p+5))) return 5;
        bendsData[j]={int(p[0]),int(p[1]),int(p[2]),p[3],1/(h2*p[4]),read(p+5),{0,0,0}};
    }
    V axis={1,0,0};
    for(int f=0;f<frames;f++) {
        const double *action=driver+4*n*f;
        double *bits=flags+n*f;
        for(int i=0;i<n;i++) {
            const double *p=action+4*i;
            if(!index(*p,2) || (*p>0 && !position(read(p+1)))) return 6;
            w[i]=(*p>0) ? 0. : 1/mass[i];
            bits[i]=*p;
        }
        if(f<2) continue;
        for(int s=0;s<sub;s++) {
            for(int i=0;i<n;i++) {
                old[i]=x[i];
                if(w[i]==0) {
                    // Ramp a new grip in from the last predicted point, never
                    // from a measured location at the previous free frame.
                    V target=read(action+4*i+1);
                    x[i]+=(target-x[i])*(1./(sub-s));
                } else x[i]+=(x[i]-prev[i])*damping+g*h2;
                prev[i]=old[i];
            }
            V chord=x[int(scene[14])]-x[int(scene[13])];
            chord.z=0;
            axis=normal(chord,axis);
            for(int j=0;j<ne;j++) e[j].lambda=0;
            for(int j=0;j<nb;j++) bendsData[j].lambda={0,0,0};
            for(int k=0;k<iters;k++) {
                // Alternate constraint order to limit directional bias.
                for(int j=0;j<nb;j++) bendsData[(k&1)?nb-1-j:j].solve(x,w,axis);
                for(int j=0;j<ne;j++) e[(k&1)?ne-1-j:j].solve(x,w);
                if(self) for(int a=0;a<ne;a++) for(int b=a+1;b<ne;b++)
                    separate(e[a],e[b],x,w,bits,radius);
                if(ball>0) for(int a=0;a<ne;a++)
                    against_ball(e[a],x,old,w,bits,sphere,ball+radius,mu);
                if(floor>-999) for(int i=0;i<n;i++) if(w[i]>0) {
                    double penetration=floor+radius-x[i].z;
                    if(penetration>0) {
                        project(x[i],old[i],{0,0,1},penetration,mu);
                        bits[i]=int(bits[i])|2;
                    }
                }
            }
        }
        for(int i=0;i<n;i++) {
            if(!position(x[i])) return 7;
            store(out+3*(f*n+i),x[i]);
        }
    }
    return 0;
}
