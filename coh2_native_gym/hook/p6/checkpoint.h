// Included by the generated C/C++ policy header.
typedef struct {
    char magic[16];
    int32_t faction, generation, team_size, count;
    float reserved_wr;
    int32_t version, reserved[2];
} TeamHeader;

static inline bool valid_actor(const Coh2LnnMoeModel *m) {
    if (m->team_size<2 || m->team_size>4 || m->generation<0 ||
        m->faction<0 || m->faction>1) return false;
    for (int i=0; i<COH2_LNN_MOE_PARAMS; ++i)
        if (!isfinite(m->w[i])) return false;
    return true;
}

static inline bool coh2_model_load(const char *path, Coh2LnnMoeModel *m) {
    FILE *f=fopen(path,"rb");
    if (!f) return false;
    TeamHeader h;
    bool ok=fread(&h,sizeof h,1,f)==1 && !memcmp(h.magic,"COH2TEAM_CFC_V2",16)
        && h.version==2 && h.count==COH2_LNN_MOE_PARAMS && !h.reserved_wr
        && !h.reserved[0] && !h.reserved[1] && fread(m->w,sizeof m->w,1,f)==1
        && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    if (!ok) return false;
    m->team_size=h.team_size;
    m->generation=h.generation;
    m->faction=h.faction;
    m->loaded=valid_actor(m);
    return m->loaded;
}

static inline bool coh2_model_save(const char *path, const Coh2LnnMoeModel *m) {
    if (!valid_actor(m)) return false;
    TeamHeader h={"COH2TEAM_CFC_V2",m->faction,m->generation,m->team_size,COH2_LNN_MOE_PARAMS,0,2,{0,0}};
    char tmp[640];
    if (snprintf(tmp,sizeof tmp,"%s.p6.tmp",path)>=(int)sizeof tmp) return false;
    FILE *f=fopen(tmp,"wb");
    if (!f) return false;
    bool ok=fwrite(&h,sizeof h,1,f)==1 && fwrite(m->w,sizeof m->w,1,f)==1 && !fflush(f)
        && !_commit(_fileno(f));
    if (!fclose(f) && ok && MoveFileExA(tmp,path,MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)) return true;
    remove(tmp);
    return false;
}
