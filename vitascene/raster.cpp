#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

struct V {double x,y,z;};
constexpr double nearZ=0.015;
static V clip(V a,V b) {
  double t=(nearZ-a.z)/(b.z-a.z);
  return {a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),nearZ};
}
extern "C" void rasterize(int w,int h,int n,const double *xyz,const double *P,const double *K,
                          const uint8_t *rgba,const int *labels,uint8_t *rgb,float *dep,int *owner) {
  // Positions are world coordinates. P contains the world-to-camera rigid matrix.
  // Depth and owner always describe the first opaque hit. Keep one front pane
  // for the stylized preview, including when its far side sees only background.
  std::vector<float> pane;
  std::vector<int> tint;
  for(int pass=0;pass<2;pass++){
    for(int idx=0;idx<n;idx++){
      const uint8_t *color=rgba+4*idx;
      if((color[3]!=255)!=bool(pass)) continue;
      if(!color[3])continue;
      if(pass && pane.empty()) {
        pane.assign(dep,dep+w*h);
        tint.assign(w*h,-1);
      }
      V q[3],tri[4];
      for(int i=0;i<3;i++){
        const double *u=xyz+9*idx+3*i;
        auto dot=[&](int j){return P[j]*u[0]+P[j+1]*u[1]+P[j+2]*u[2]+P[j+3];};
        q[i]={dot(0),dot(4),dot(8)};
      }
      int count=0;
      for(int i=0;i<3;i++){
        V a=q[(i+2)%3], b=q[i];
        if((a.z>=nearZ)!=(b.z>=nearZ))tri[count++]=clip(a,b);
        if(b.z>=nearZ)tri[count++]=b;
      }
      if(count<3)continue;
      for(int i=0;i<count;i++){
        V a=tri[i];
        tri[i]={(K[0]*a.x+K[1]*a.y)/a.z+K[2],(K[3]*a.x+K[4]*a.y)/a.z+K[5],1./a.z};
      }
      for(int j=1;j<count-1;j++){
        V a=tri[0],b=tri[j],c=tri[j+1];
        double l=std::max(0.,std::ceil(std::min({a.x,b.x,c.x})-1.e-8));
        double r=std::min(w-1.,std::floor(std::max({a.x,b.x,c.x})+1.e-8));
        double t=std::max(0.,std::ceil(std::min({a.y,b.y,c.y})-1.e-8));
        double d=std::min(h-1.,std::floor(std::max({a.y,b.y,c.y})+1.e-8));
        if(l>r||t>d)continue;
        double abx=b.x-a.x, aby=b.y-a.y, acx=c.x-a.x, acy=c.y-a.y;
        double det=abx*acy-aby*acx;
        if(std::abs(det)<1e-15)continue;
        double inv=1./det;
        for(int y=int(t);y<=int(d);y++)for(int x=int(l);x<=int(r);x++){
          double u=((x-a.x)*acy-(y-a.y)*acx)*inv;
          double v=((y-a.y)*abx-(x-a.x)*aby)*inv;
          if(u< -1e-9||v< -1e-9||u+v>1.+1e-9)continue;
          float z=float(1./((1-u-v)*a.z+u*b.z+v*c.z));
          int p=y*w+x;
          if(z>=dep[p]||!(z>0))continue;
          if(pass) {
            if(z<pane[p]) {pane[p]=z; tint[p]=idx;}
            continue;
          }
          dep[p]=z; owner[p]=labels[idx];
          for(int k=0;k<3;k++) rgb[3*p+k]=color[k];
        }
      }
    }
  }
  for(int p=0;p<int(tint.size());p++) {
    if(tint[p]<0)continue;
    const uint8_t *color=rgba+4*tint[p];
    for(int k=0;k<3;k++){
      uint8_t &dst=rgb[3*p+k];
      dst=(color[k]*color[3]+dst*(255-color[3])+127)/255;
    }
  }
}
