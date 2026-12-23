#pragma once
// Slot 0 is human. Interleaved physical enemies must always be Expert.
inline bool decodeDifficulties(const char* raw, int count, unsigned& code) {
    code=0;
    if (!raw || count<4 || count>8 || count%2 || raw[0]!='0') return false;
    for (int i=0;i<count;++i) {
        if (raw[i]<'0' || raw[i]>'3' || ((i&1) && raw[i]!='3')) return false;
        code|=unsigned(raw[i]-'0')<<(2*i);
    }
    return raw[count]=='\0';
}
inline int level(unsigned code,int slot) { return (code>>(slot*2))&3u; }
