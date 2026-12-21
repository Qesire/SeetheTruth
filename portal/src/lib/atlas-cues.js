// Each entry starts at an original line and lasts until the next cue.
// A pair names the Wan and H3 witnesses for a shared question. These are
// locations in the existing model, never new operations or simulated edges.
export const lectureCues = {
  'atlas-address': '1position 3qrope 12krope 16v 28context 32position 38scores',
  'atlas-advance': '1grid 3clock 15nextV 19vout 28vout/aout 30nextV/nextA 38grid',
  'atlas-gate': '1gate 3afterSelf 15afterCross/afterSelf 17ffgate 19act/silu 29down 31afterFFN',
  'atlas-layers': '1residual 3norm 11context 15afterSelf 25afterFFN 27residual 31afterFFN',
  'atlas-mass': '1prob 3kPacked/k 7vPacked/v 13validLength/prob 15scores 19scaled 24prob 28context 30prob 40context 46crossprob/prob',
  'atlas-modalities': '1text/condition 3conditioning/reference 7time 9crossq/q 18crosscontext/context 22nextV 26vout/nextA 29nextV 33rgb/stereo',
  'atlas-modules': '1q 3k 7v 10context 14scores 18prob 26context 30out 36afterSelf',
  'atlas-norm': '1norm 3norm 17conditioned 21qnorm 28residual 36afterSelf 40norm2',
  'atlas-projection': '1out 3out 15context 22out 35q 37k 39v 41out',
  'atlas-relay': '1afterFFN 3context 9afterSelf 15act 19afterFFN 25vhead',
  'atlas-reuse': '1text/condition 3crossk/k 13crossv/v 19clock 25textUp/refined',
  'atlas-support': '1decode0/unpack 3vout/targetV 9decode0/decoder0 18rgb/pixels 24rgb/mono 30rgb/wave 32rgb/delivery',
  '01_INPUT_BRANCHES':
    '1image 7pad 9vae0 11mask 13conditioning 15prompt 17noise 19grid 22patchConv 24crossq 26nextV 30concat 34patchConv 39patchRows 45conditioning 47patchConv 53crossk 54crossv 59time 60position 64patchRows 70vae0 78mod 86conditioning',
  'PORTAL_REVIEW':
    '1noise 7patchConv 13clock 17grid 21nextV 28concat 32patchConv 46patchRows 54patch 58scores 64out',
  '03_INFORMATION_DEPENDENCY':
    '1residual 5patchRows 9residual 13time 15mod 17conditioned 19text 21crossk 23afterCross 25conditioning 34residual 39params 45norm 54conditioned 61norm 65params 66conditioned 67afterSelf 68afterCross 69affine 70afterFFN 71params 72conditioned 73ffgate 75patchConv 82norm 88q 94afterFFN 99patchRows 105nextV 111residual',
  'MECHANISM_REVIEW':
    '1clock 7grid 12conditioning 19nextV 27patchConv 34norm 37conditioned 38afterSelf 39afterCross 40affine 41afterFFN 42ln3 44norm 47conditioned 51q 73patch 83text 91afterFFN',
  '04_SELF_ATTENTION':
    '1context 9patchConv 13residual 17norm 21q 25k 27scores 29v 31qnorm 33position 37qrope 39krope 41scaled 44context 48qrope 50scores 52q 56scores 58prob 60context 64q 65k 66v 67scores 69prob 71context 73gate 74afterSelf 75residual 78prob 82context 90out 92gate 94afterSelf 96q 98k 100prob 102context 104afterSelf 108prob 115out 118afterSelf',
  '04_SELF_ATTENTION_LAB':
    '1residual 9norm 15norm 21conditioned 27qnorm 30knorm 32vheads 35q 43v 45qnorm 49qheads 51qrope 62krope 71scores 75scaled 77prob 91context 122out 132gate 136afterSelf 142patchRows 144q 150prob 154context 160afterSelf',
  '05_CROSS_ATTENTION':
    '1crossq 11conditioning 13afterSelf 15prompt 17patchConv 19text 21crossk 23ln3 25crossq 27mod 29crossq 33crossk 36crossprob 41crosscontext 43crossk 45crossout 50afterCross 56crossq 60afterSelf 62crossk 64crosscontext 66afterSelf 67crossq 68crossv 70afterCross 72crossq 76afterFFN 78nextV 84patchConv 88afterSelf 89afterCross 90crossk 91afterFFN 92prob 93vhead 94text 95nextV 97afterSelf 100text 102clock 104crossk 108crossv 110crosscontext 112crossscores 119crossprob 121crosscontext 123afterCross 127crossq 129crossk 133crosscontext 140afterCross 143norm2',
  '05_CROSS_ATTENTION_LAB':
    '1crossq 11afterSelf 17ln3 23crossq 36crossk 42crossv 46crossscores 50crossscaled 54crossprob 65crosscontext 75crossout 82afterCross 84crossq 92crossk 96crossv 102crossprob 115text 121crossk 123afterCross',
  'LITERATURE_AUDIT_20261211':
    '1scores 7patchConv 11residual 25patchRows 31crossk 37qrope 43prob 47act 52scores 65crossq 70crossprob',
  '06_FFN':
    '1afterCross 11afterCross 19residual 21norm2 25norm2 33affine 37up 43act 49down 53ffgate 55afterFFN 59ffgate 61afterFFN 67act 71down 75act 80affine 82norm2 85affine 86up 87act 88down 92act 94ffgate 98afterFFN 105act 111up 115down 117afterFFN 124norm2 128afterFFN',
  '06_FFN_LAB':
    '1up 15afterCross 21afterSelf 22afterCross 23norm2 24affine 26up 27act 28down 29ffgate 31afterFFN 35afterCross 38affine 39up 40down 48up 56act 62down 71ffgate 77afterFFN 96act 102down 111afterFFN',
  '02_FLOW_MATCHING_AND_SAMPLING':
    '1noise 5vhead 11noise 15time 20vout 29nextV 33grid 37clock 41nextV 45clock 51nextV 56vout 60grid 67clock 72vout 77nextV 79vhead 80nextV 84afterFFN 89nextV 96grid 105vout',
  '08B_WAN_WHOLE_SYSTEM':
    '1nextV 5grid 13vhead 20conditioning 25text 30mod 36crossk 42crossv 51time 59params 63afterSelf 69crossq 75concat 79patchConv 85afterFFN 102vhead 108nextV 114decode0 125patchRows 136scores 146ffgate 154crossk 171scores 187nextV',
  'RESEARCH_OPPORTUNITIES':
    '1patchConv 7conditioning 11patchRows 15grid 23conditioning 25vae0 28patchConv 32mask 35crossk 37textUp 38crossv 42crossq 47time 49clock 53position 54qrope 57mod 60patchRows 66vae0 74params 80nextV 86residual',
  'RESEARCH_PRIORITY_QUEUE':
    '1patch 9scores 13up 19scores 24crossk 32patchRows 40prob 48text 50crossk 55afterSelf 64crossprob',
  '07A_WAN_WHOLE_MODEL':
    '1residual 7residual 15norm 19scores 21conditioned 26afterSelf 29afterCross 32affine 35afterFFN 41qnorm 54crossq 63crossk 70crosscontext 78afterCross 86afterFFN 96residual 114position 120qrope 129krope 139scores 145patchRows 158prob 162final 166scale 168vhead 177vout 179vhead 187afterFFN 194vout 202nextV 212clock 223crosscontext 236tokenize 240t50 244t526 246textUp 248pad 252vae0 257conditioning 261decode0 272rgb 276nextV',
  '02B_H3_INPUT_AND_LOOP':
    '1image 5prompt 9grid 13qwenInputs 17visionPatch 19condition 21framePixels 23vaeStats 25reference 27anoise 31arows 35vnoise 37vrows 39position 43poswave 51clock 58time 62vout 66aout 72nextV 78nextA 80patch 84targetV 86unpack 88stereo 90reference 96nextV',
  '05F_H3_NATIVE_GEOMETRY_AND_LAYOUT':
    '1position 7layout 15vrows 23arows 27video 41patch 62position 72qrope 80scores 84krope 105prob 113context 123scores 125q 135scores 145qnorm 163krope 167knorm 183krope 198scaled 215context 237scores 251k 265prob 275scores 291qrope 306prob 314patch 326scores 340context 352prob',
  '05G_H3_EXECUTION_MECHANISM_REVIEW':
    '1patch 7position 16qwenInputs 18condition 22vnoise 23vrows 24position 25video 26conditioned 27q 28qnorm 29qrope 30scores 31prob 32afterFFN 33nextV 35visionPatch 37vae0 43vaeStats 44vnoise 45mono 46anoise 47wordRows 48visionMap 50framePixels 52position 60poswave 64layout 68residual 72refine0 76refined 78mod 82conditioned 87q 91qnorm 93knorm 94v 99qrope 105krope 106scaled 109prob 113context 114prob 119out 127afterSelf 132act 137afterFFN 141position 143patch 158scores 167prob 176context 182layout 184video 190audio 196arows 213krope 217scores 221q 229context 241prob 260k 270position 272qnorm 289krope 313scores 324prob 330context 347vhead 351ahead 359nextV 363nextA 370afterSelf 383scores 385position 397context 409delivery',
  '05B_H3_SINGLE_STREAM':
    '1condition 5prompt 9video 11anoise 13qwenInputs 17patch 19video 21position 23time 25tokens 27condition 29q 31scores 33mod 35qnorm 37norm 39conditioned 41prob 43scores 45prob 47scaled 49prob 51context 56prob 60context 62prob 64scores 66prob 68context 70afterSelf 72q 74k 76gate 78afterSelf 82context 83afterFFN 85v 87scores 89context 91afterFFN 93residual 95nextV 97patch 99condition 103reference 104mod 105k 106v 108k 110vhead 112q 114q 116context 118out 120afterSelf 122vout 124audio 126scores 128k 130prob 132context 134targetV 136prob 143afterFFN 145condition 150afterSelf 152patch 156reference 157scores 158time',
  '05C_H3_SPARSE_ROPE_TRANSFER':
    '1prob 7scores 13video 19audio 35scaled 37context 48prob 56context 64prob 76scores 78position 92k 100prob 109qrope 119krope 127position 137qnorm 143krope 154scores 165prob 176qrope 189qnorm 200krope 211scores 222scaled 235context 237afterSelf 243prob 256qrope 268context 286scores',
  '05E_H3_NATIVE_BORDER_COMPLETION':
    '1scores 7scores 18krope 28q 37k 39scaled 49scores 55krope 75scores 90scaled 98prob 109context 120prob 124context 147prob 172out 191afterSelf 203qrope 215position 226audio 228k 244scores 258context 268prob 285scaled',
  '06B_H3_FFN':
    '1afterSelf 11context 15v 17out 19afterSelf 21norm2 23gate 25afterSelf 27affine 29silu 31down 33act 38up 40afterSelf 43affine 44act 45afterFFN 49glu 51act 53silu 57afterSelf 61norm2 63up 65act 69down 74ffgate 80afterFFN 86ffgate 90q 92v 96afterFFN 98vhead 102ahead 104targetV 110afterFFN 114aout 118act 125afterFFN',
  '05D_H3_FUNCTIONAL_SPARSE_METHOD':
    '1afterSelf 7context 17out 26krope 37prob 45context 53scaled 70prob 80position 92scores 102context 126scores 130afterSelf 143prob 161context 171afterFFN 195scores 203k 205qrope 217prob 225afterSelf 244context 260vout 264aout 268delivery 274prob 278scores',
  '08D_CONDITIONAL_RELAY':
    '1afterSelf 5condition 11k 21refined 27context 38afterSelf 47afterFFN 58residual 72context 80afterFFN',
  '10_H3_CAUSAL_RECEIVER_SPARSITY':
    '1q 5afterFFN 17residual 29k 39context 43afterFFN 45q 46k 47scores 48afterFFN 49prob 50k 51context 53prob 60scores 80prob 93norm2 105act 112afterFFN 131k 133scaled 145qrope 168krope 181position 192context 194afterSelf 206scores 214prob 226out 244context 265scores 287nextV 309afterFFN 334prob 351context 359afterFFN',
  '10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING':
    '1prob 5context 19prob 32v 38q 51scores 61context 72afterFFN 84k 101out 114scores 129prob 145context 155gate 163k 176afterFFN',
  '10B_RECEIVER_METHOD_LITERATURE_BOUNDARY':
    '1context 5afterFFN 23q 29scores 42prob 50context',
  '11_H3_METHOD_CORE_AND_MODAL_GEOMETRY':
    '1position 5afterSelf 13residual 15q 28scores 37context 47prob 62afterFFN 81position 89layout 101arows 109patch 111position 124scores 145video 161prob 179context 189krope 208out 223gate 242afterFFN 251q 259scores 271context',
  '08A_H3_CAUSAL_LIFECYCLE':
    '1condition 5refined 15reference 21patch 29vrows 34arows 41condition 46time 54languageMap 56finalText 60refine0 64position 66mod 70adaIndex 74q 84out 94targetV 98vhead 114afterSelf 124context 144afterFFN 148nextV 154nextA 161unpack 167wave 169afterFFN 190condition 206context',
  '07B_H3_WHOLE_MODEL':
    '1condition 7qwenInputs 9visionPatch 11visionMap 13merge 15lang0 17finalText 19condition 21framePixels 23vae0 25vaeStats 27refNoise 29reference 31vrows 33arows 35refined 37patch 39residual 41time 43clock 45mod 47qnorm 49krope 51context 53conditioned 56afterSelf 59out 61norm2 63silu 65affine 68afterFFN 71down 73residual 75params 77afterFFN 79q 81final 83scale 85ahead 87nextV 89nextA 91unpack 93videoIn 95decoder0 97pixels 99rgb 101mono 103audioIn 105amp0 107sampleRate 109stereo 111scores 115afterFFN 117aout 120delivery',
  '06C_FFN_INTERVENTIONS':
    '1afterSelf 9context 17afterSelf 22norm2 30act 32down 36ffgate 42afterFFN 50norm 59vhead 69nextV 77afterFFN 88down',
  '07_WAN_H3_COMPLETE_TOWERS':
    '1residual 9params 19norm 27afterSelf 29afterCross/norm2 31afterFFN 38crossq/q 44crosscontext/context 48t50/visionPatch 54vae0 61decode0/unpack 68rgb/delivery 72nextV 84residual',
  '08_FULL_STRUCTURE_RESEARCH_SPECTRUM':
    '1patch 12position 24tokenize/qwenInputs 29text/condition 30time 31patch 32position 33qrope 34prob 35context 36scores 37out 38act 39afterSelf 40residual 41vhead 42nextV 43clock 44afterFFN 45grid 46decode0/unpack 47rgb/stereo 48context 49gate 50rgb/delivery 56crossk/k 66mod 74vhead/targetV 76t526/finalText 80vhead 92crossq/q 98scores 109context 119out 127afterSelf 144afterFFN 154nextV 172vout/aout 185context 203prob 224afterFFN 231patch 249text/condition 251t526/finalText 268conditioning/reference 285crossk/k 302mod 319patchRows/video 336position 353qrope 370prob 387afterSelf 404position 421out 438ffgate 455act 472norm 489vhead/targetV 506nextV 523clock 540crossv/v 557grid 574decode0/unpack 591rgb/stereo 608scores 625gate 642rgb/delivery 660afterFFN',
  '08C_LITERATURE_AUDIT':
    '1out 5prob 17scores 36context 42out 59gate 70context 82position 84qrope 90scores 96context 102afterSelf 104out 112gate 130afterFFN 143prob 156nextV',
  'MECHANISM_LITERATURE_MATRIX':
    '1scores 7patch 26conditioning/reference 40mod 54scores 63prob 70act 81nextV 106out 117crossk/k 123crossprob/prob 129crosscontext/context',
  '08E_RESEARCH_PRIORITY_AND_DISCRIMINATING_TESTS':
    '1context 5afterSelf 11prob 27scores 43out 45gate 53afterFFN 66q 74vout 89nextV 93context',
  '09_CONSTRUCTIVE_PHASE_RECOVERY':
    '1context 5v 23scores 31prob 41context 49position 51qrope 63krope 91scores 107prob 122position 146context 174prob 193q 197scores 218context 230scaled 259prob 283k 305v 307context 327k 340scores 362context 368prob 382qrope 418krope 448scores 473prob 508context 525prob 544qnorm 546knorm 566position 578afterSelf 584prob 604context 617afterFFN 633nextV',
  '09A_CONSTRUCTION_LITERATURE':
    '1context 5prob 26context 48scores 63position 73qrope 90krope 98qnorm 106knorm 120qrope 126krope 155scores 161scaled 184v 190context 216q 222k 230prob 237context 249qrope 255scores 280prob 292context 303afterSelf',
  '09B_FULL_SPECTRUM_SOLUTIONS':
    '1patch 7t526/finalText 23conditioning/reference 39crossk/k 55mod 71patchConv/video 87position 103krope 119prob 135afterSelf 151position 167out 183ffgate 199act 215norm 231vhead/targetV 247nextV 263clock 279crossv/v 295grid 311decode0/unpack 327rgb/stereo 343scores 359gate 375rgb/delivery',
};

export function cueList(id, model) {
  return lectureCues[id].split(' ').map(pair => {
    const [,start,first,second] = /^(\d+)(\w+)(?:\/(\w+))?$/.exec(pair);
    return { start:Number(start), op:model === 'h3' && second || first };
  });
}
