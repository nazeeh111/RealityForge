// One binary reading followed by a reset and a move. Compare the two-branch
// policy against the nominal best constant move under the SAME loss table.
// No runtime imports. Row-major double arrays for native and WebAssembly.
namespace {
constexpr int Max = 32;
double larger(double x, double y) { return x>y?x:y; }
double smaller(double x, double y) { return x<y?x:y; }
bool range(double x,double bound) {return x>=-bound && x<=bound;}

struct Choice {
    double change=0.0, threshold=0.0;
    int probe=-1,no,yes;
    void offer(double value, double th, int k, int a,int b) {
        if(value<change-1.e-11) {
            change=value;
            probe=k;threshold=th;no=a;yes=b;
        }
    }
};

void insert(double *knots,int n,double x) {
    int j=n;
    while(j>0 && knots[j-1]>x) {
        knots[j]=knots[j-1];
        --j;
    }
    knots[j]=x;
}

// Given the affine costs at both ends of an interval, minimize their upper
// envelope. A minimum is at a boundary or a crossing. Checking only the
// sensor knots can miss a strict interior minimum under prior uncertainty.
void interior(int n, const double *left,const double *right,double lower,double upper,
              int k,int a,int b,Choice& best) {
    double bound=-1.e30;
    int l=0,r=0;
    for(int i=0;i<n;i++){
        bound=larger(bound,smaller(left[i],right[i]));
        if(left[i]>left[l])l=i;
        if(right[i]>right[r])r=i;
    }
    if(bound>=best.change || l==r || right[l]>=left[l] || left[r]>=right[r])return;
    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
        double x=left[i]-left[j],y=right[i]-right[j];
        if((x>=0&&y>=0)||(x<=0&&y<=0))continue;
        double u=x/(x-y);
        double value=-1.e30;
        for(int t=0;t<n;t++) {
            value=larger(value,left[t]+u*(right[t]-left[t]));
            if(value>=best.change)break;
        }
        best.offer(value,lower+u*(upper-lower),k,a,b);
    }
}
} // namespace

// w[n]. losses[actions,n], means[probes,n]. All errors are in the same
// units as their corresponding data. out[6]: gain,k,threshold,no,yes,base.
// A probe index of -1 means insufficient evidence to depart from base.
extern "C" int rf_protect(int n,int actions,int probes,double noise,double bias,
    double loss_error,double contamination,const double *w,const double *loss,
    const double *means,double *out) {
    if(n<1||n>Max||actions<1||actions>64||probes<1||probes>50000||
       !w||!loss||!means||!out||!(noise>=1.e-6&&noise<=1.e6)||
       !(bias>=0&&bias<=1.e6&&loss_error>=0&&loss_error<=1.e6)||
       !(contamination>=0&&contamination<=1))return 1;
    double total=0;
    for(int i=0;i<n;i++){
        if(!(w[i]>=0&&w[i]<=1))return 2;
        total+=w[i];
    }
    if(total<=1.e-12)return 2;
    int base=0;double record=1.e30;
    for(int a=0;a<actions;a++) {
        double cost=0;
        for(int i=0;i<n;i++){
            double c=loss[a*n+i];
            if(!(c>=0&&c<=1.e9))return 3;
            cost+=w[i]*c;
        }
        if(cost<record){base=a;record=cost;}
    }
    Choice best;best.no=best.yes=base;
    double gap[64*Max];
    for(int a=0;a<actions;a++)for(int i=0;i<n;i++){
        double lower=larger(0.,loss[base*n+i]-loss_error);
        gap[a*n+i]=a==base?0.:loss[a*n+i]+loss_error-lower;
    }
    for(int k=0;k<probes;k++) {
        const double *mu=means+k*n;
        for(int i=0;i<n;i++)if(!range(mu[i],1.e9))return 4;
        for(int a=0;a<actions;a++)for(int b=0;b<actions;b++){
            if(a==b)continue;
            double knots[2*Max],start[Max],slope[Max],end[Max];
            for(int i=0;i<n;i++){
                start[i]=gap[a*n+i];
                slope[i]=gap[b*n+i]-start[i];
                end[i]=mu[i]+(slope[i]>0?bias:-bias);
                insert(knots,2*i,end[i]-noise);
                insert(knots,2*i+1,end[i]+noise);
            }
            double values[2][Max],lo=0.;
            int which=0;
            for(int h=0;h<2*n;h++){
                const double th=knots[h];
                if(h && th==lo)continue;
                double *v=values[which];
                double avg=0.,worst=-1.e30;
                for(int i=0;i<n;i++){
                    double p=smaller(1.,larger(0.,.5+(end[i]-th)/(2*noise)));
                    v[i]=start[i]+p*slope[i];
                    avg+=w[i]*v[i];
                    worst=larger(worst,v[i]);
                }
                avg*=(1.-contamination)/total;
                best.offer(avg+contamination*worst,th,k,a,b);
                if(contamination>0){
                    for(int i=0;i<n;i++)v[i]=avg+contamination*v[i];
                    if(h)interior(n,values[1-which],v,lo,th,k,a,b,best);
                }
                lo=th;
                which=1-which;
            }
        }
    }
    out[0]=-best.change;out[1]=best.probe;out[2]=best.threshold;
    out[3]=best.no;out[4]=best.yes;out[5]=base;
    return 0;
}
