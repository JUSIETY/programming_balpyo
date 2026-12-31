Door Kickers 2 요원 이동 모션 데이터
=====================================
게임 원본 애니메이션(.khm)에서 몸 위치와 주요 관절만 뽑은 데이터입니다.
동작 목록은 index.csv, 전체 모습은 preview.png 를 보세요.

폴더: rifle(소총) / pistol(권총) / shield(방패) / unarmed(맨손)
동작마다 같은 이름의 파일이 2개 있습니다.
  .csv  몸 위치 + 관절 위치
  .npz  위 내용 + 관절 회전(쿼터니언), numpy 용

좌표
  단위 m, 30 fps, 캐릭터 기준 좌표: x=앞, y=왼쪽, z=위 (Isaac Sim 과 같은 Z-up)
  바닥은 z=0 근처입니다. 발끝이 최대 4 cm 정도 바닥 아래로 내려가는 프레임이 있습니다(원본 그대로).
  build_dk2_isaac_env.py 로 만든 맵에 놓을 때: 그 스크립트는 게임 좌표를 (x,-z,y)로
  바꾸므로, 게임에서 회전값이 없는 캐릭터의 정면은 USD 의 -Y 방향(z축 -90도 회전)입니다.

관절 19개 (npz 순서)
  pelvis, spine, chest, neck, head,
  left_ shoulder, elbow, wrist, hip, knee, ankle, toe, right_ 도 같은 순서
  body = 몸 중심(골반). CSV 의 body_x/y/z 는 pelvis 위치와 같습니다.

npz 항목
  fps, time_s, joint_names, parent_index(-1 = 최상위)
  body_pos [프레임,3], joint_pos [프레임,관절,3]
  joint_rot_global_wxyz [프레임,관절,4]  기본 자세 대비 회전, 캐릭터 좌표 기준
  joint_rot_local_wxyz  [프레임,관절,4]  위 회전을 부모 관절 기준으로 나타낸 값
  rest_joint_pos [관절,3]  기본 자세(정면, 팔을 비스듬히 내린 자세)의 관절 위치

알아둘 점
  1. 제자리 모션입니다. 앞으로 나아가는 이동은 들어 있지 않습니다.
     index.csv 의 속도를 곱해 직접 더해야 합니다.
     - game_sync_speed_mps: 게임 설정의 기준 속도. 빈칸은 설정에 값이 없는 동작입니다.
     - foot_estimated_speed_mps: 땅에 디딘 발의 속도로 추정한 값(원래 재생 속도 기준).
       발 미끄러짐을 줄이려면 이 값이 더 맞습니다. 질주/달리기는 디딘 프레임이 적어 오차가 큽니다.
  2. 마지막 프레임은 첫 프레임과 같습니다. 반복 재생할 때는 마지막 프레임을 빼세요.
  3. 옆걸음 이름은 실제 이동 방향(캐릭터 기준)입니다. 게임 원본 이름과 반대입니다.
     원본 walk_left_aim(strafe_l) -> strafe_right_aim
     원본 walk_right_aim(strafe_r) -> strafe_left_aim
     strafe_right_aim 은 원본부터 몸 중심이 왼쪽으로 약 0.2 m 치우쳐 있습니다.
  4. crouch_walk_backward 는 게임 설정(speed=-1)대로 앉아서 전진을 거꾸로 재생한 것입니다.
  5. 따로 넣지 않은 동작
     - 방패 후진: 원본 walk_back_aim 의 다리가 전진과 같아 제외
     - 방패 앉아 걷기/질주: 게임 설정상 권총 동작을 같이 씀
     - 맨손 후진: 전진과 같은 파일, 맨손 옆걸음/앉아서 후진: 권총 동작을 같이 씀
     - 근접무기(적 전용), 민간인/자폭병 달리기: 요원 동작이 아니라 제외
  6. 애니메이션 파일 자체의 값입니다. 게임 실행 중에 더해지는 상체 조준 회전이나
     소총 왼손 위치 보정(IK)은 반영되어 있지 않습니다.
