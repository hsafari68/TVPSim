layout(std430,binding=7) readonly buffer ActiveLines { int activeLines[]; };
uniform int lineCount;

uniform int axis;
void lineGeometry(int line,out int start,out int stride,out int length) {
    length=shape[axis];
    if(axis==0) { start=line;stride=shape.y*shape.z; }
    else if(axis==1) { start=(line/shape.z)*shape.y*shape.z+line%shape.z;stride=shape.z; }
    else { start=line*shape.z;stride=1; }
}
double bc(int col,int face,int key) {return constants[30+21*col+3*face+key];}
double faceConductance(double D,double dx,int col,int face) {
    int mode=int(bc(col,face,0));double tr=bc(col,face,2);
    if(mode==1) return 2.0lf*D/(dx*dx);
    if(mode==2 && tr>0.0lf && D>0.0lf) return 1.0lf/(1.0lf/tr+dx/(2.0lf*D))/dx;
    return 0.0lf;
}
void systemAt(int j,int k,int length,int stride,int col,out double a,out double b,out double c,out double d) {
    a=0.0lf;b=1.0lf;c=0.0lf;d=cell(j,col==0?2:4);
    if(mask[j]==0u) return;
    double D=col==0?diffusion[j]:p(26)/p(25),dx=spacing[axis];
    for(int side=0;side<2;side++) {
        int near=k+(side==0?-1:1),ij=j+(side==0?-stride:stride);
        if(near>=0 && near<length && mask[ij]!=0u) {
            double Dn=col==0?diffusion[ij]:p(26)/p(25);
            double q=stepSize*harmonic(D,Dn)/(dx*dx);
            b+=q;if(side==0) a=-q;else c=-q;
        } else {
            int face=(near<0 || near>=length)?2*axis+side:6;
            double q=stepSize*faceConductance(D,dx,col,face);
            b+=q;d+=q*bc(col,face,1);
        }
    }
}
