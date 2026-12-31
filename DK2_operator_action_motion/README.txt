Door Kickers 2 요원 문/투척 모션 데이터
=======================================
door_open(문 열기) / door_kick(문 차기) / grenade_throw(투척) / melee(근접 공격)
목록은 index.csv, 전체 모습은 preview.png 를 보세요.

형식은 DK2_operator_walk_motion 과 같습니다.
  .csv 몸 위치 + 관절 위치 / .npz 회전값 포함
  단위 m, 30 fps, x=앞, y=왼쪽, z=위, 관절 19개
  npz 항목 설명은 DK2_operator_walk_motion\README.txt 참고

index.csv 의 프레임 값 (0부터 셉니다)
  game_event_frame    게임 설정에 적힌 이벤트 프레임(차기/근접=타격, 투척=손에서 놓는 시점으로 보임). 빈칸은 설정에 없음
  measured_key_frame  모션에서 잰 값
                      문 열기=손을 가장 멀리 뻗은 때, 차기=다리를 가장 멀리 뻗은 때, 투척=손이 가장 빠른 때, 근접=손이나 발을 가장 앞으로 뻗은 때

알아둘 점
  1. 투척 모션은 수류탄/섬광탄/연막탄/스팅어/화염병이 모두 같은 것을 씁니다. 종류별 모션은 따로 없습니다.
     던진 물체의 궤적은 들어 있지 않습니다.
  2. rifle_door_kick_left/right 는 게임 이벤트가 22 프레임이지만, 다리가 다 뻗는 때는 33/37 프레임입니다.
  3. door_open_left/right 는 게임 원본 이름입니다. 문이 어느 쪽에 있는지는 확인하지 못했습니다.
     실제 움직임은 둘 다 왼손을 쓰며,
     left  = 오른발을 내디디며 앞으로 길게 뻗음
     right = 짧게 뻗었다가 몸 쪽으로 되돌림
  4. 1회 재생 동작입니다. 반복용이 아닙니다.
  5. 재생 시간은 원본 파일 기준입니다. 게임 설정값은 문 열기 1.0초, 투척 1.0초(코너 1.4초)라서
     게임에서는 더 빠르게 재생될 수 있습니다.
  6. 게임이 같은 모션을 돌려 쓰는 경우는 파일을 한 번만 넣었습니다.
     권총 좌우 차기 = rifle_door_kick_left/right
     맨손 차기 = pistol_door_kick_front, 맨손 좌우 문 열기 = pistol_door_open_left/right
     방패 좌우 문 열기 = shield_door_open
     방패 왼손 아래 던지기 = shield_grenade_throw_low_right_hand
     방패 왼쪽 코너 던지기 = shield_grenade_throw_high_right_hand
  7. 문, 총, 방패, 수류탄 같은 물체 위치는 들어 있지 않습니다. 게임 실행 중 보정(IK)도 반영되지 않았습니다.

근접 공격 (melee)
  1. 게임은 들고 있는 장비에 따라 다른 모션을 씁니다.
     melee_kick_front  = 수류탄/장비 등 총이 아닌 것을 들었을 때. 왼발을 약 0.6 m 뒤로 빼면서 오른발로 앞을 참
     melee_gun_strike  = 소총/권총을 들었을 때. 발은 고정, 오른손의 총으로 침
     melee_shield_bash = 방패를 들었을 때. 발은 고정, 왼손의 방패로 밀침
  2. melee_kick_front 는 게임이 문 차기 모션을 그대로 쓰는 것이라 rifle_door_kick_front 와 내용이 같습니다.
  3. 게임 설정값(human_params.xml): 시작 거리 1.0 m, 공격 시간 0.49초, 적이 밀려나는 거리 1.75 m, 밀려나는 시간 1.0초,
     재사용 대기 1.5초. 공격 시간이 원본 길이보다 짧아 게임에서는 더 빠르게 재생될 수 있습니다.
  4. 적이 밀려나는 모션은 넣지 않았습니다(요원 동작만). 해머를 들었을 때의 휘두르기도 제외했습니다.
